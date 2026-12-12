"""
Streaming per-channel statistics of the KV cache for many sequences (11 December 2026).

One run = one model on one text source. One forward pass per batch feeds every statistic:

  moments      power sums 1..4 per channel (all positions, and position 0 alone), saved at every snapshot of the
               sequence count (48, 128, 256, ...); per-document-group sums for jackknife intervals; sums of
               per-sequence means (effective sample size)
  time         autocovariance at lags 1..128 inside a sequence; covariance of 32 consecutive tokens (the
               quantizer's group) per channel, saved as its eigenvalues
  cross        covariance across the channels of a layer, on two halves of the documents (calibration / evaluation)
  quant        squared error and code histogram per channel for every cache format (first --quant_seqs sequences)
  sample       a bounded sample per channel for entropy estimation: for the snapshot with S sequences,
               min(T, cap / S) positions of each sequence, the same positions for all channels. The samples are
               nested, so later snapshots have the same size (cap) but come from more sequences.
  entropy      on that sample, per channel and snapshot: Vasicek spacing estimate (m = round(sqrt(n))), the
               Ebrahimi boundary-corrected version, a histogram estimate, a 4-nearest-neighbour estimate; each also
               on standard normal samples of the same size (reference); delete-one-document-group jackknife.

A channel is one coordinate (layer, kv head, dim) of the keys as cached (after RoPE) or of the values. Nothing is
pooled over heads, channels or layers. Results go to <out>/: manifest.json, snap_<S>.npz (as the run proceeds),
moments.npz, quant.npz, cross.npz, entropy.npz, examples.npz, done.json.

  python stream_stats.py --model Qwen/Qwen2.5-0.5B --dataset c4 --n_seqs 4096 --seq_len 512 --device cuda:0 \
         --corpora ../data/corpora --out ../results/stream/qwen05b/c4
"""
import argparse, hashlib, json, math, os, resource, sys, time, zlib
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "companion"))
import quantizers
import text_sources

SNAPSHOTS = (48, 128, 256, 512, 1024, 2048, 4096, 8192)
LAGS = (1, 2, 3, 4, 8, 16, 32, 64, 128)
BLOCK = 32
FORMATS = ["int:1:32", "int:2:32", "int:3:32", "int:4:32", "int:5:32", "int:6:32", "int:8:32",
           "int:4:32:per_token", "pow2:4:8:per_token", "pow2:8:8:per_token", "fp8", "fp16"]
QPROBS = (0.001, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 0.999)
LN2 = math.log(2.0)
H_N = 0.5 * math.log(2 * math.pi * math.e)


# ------------------------------------------------------------------------------------------------ models
class HF:
    flatten = False

    def __init__(self, name, dtype, device):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(name)
        try:
            self.model = AutoModelForCausalLM.from_pretrained(name, dtype=getattr(torch, dtype))
        except TypeError:
            self.model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=getattr(torch, dtype))
        self.model = self.model.to(device).eval()
        cfg = self.model.config
        self.gpt2 = cfg.model_type == "gpt2"
        self.base = self.model.transformer if self.gpt2 else self.model.model
        self.L = cfg.num_hidden_layers
        self.H = int(getattr(cfg, "num_key_value_heads", cfg.num_attention_heads))
        self.d = cfg.hidden_size // cfg.num_attention_heads
        self.vocab = cfg.vocab_size
        self.max_len = cfg.n_positions if self.gpt2 else getattr(cfg, "max_position_embeddings", None)
        self.device, self.name = device, name
        self.n_params = sum(p.numel() for p in self.model.parameters())

    def encode_batch(self, texts):
        return self.tok(texts, add_special_tokens=False)["input_ids"]

    @torch.no_grad()
    def kv(self, ids):
        out = self.base(ids.to(self.device), use_cache=True)
        c = out.past_key_values
        c = getattr(c, "self_attention_cache", c)
        if hasattr(c, "layers"):
            return [(c.layers[i].keys, c.layers[i].values) for i in range(self.L)]
        if hasattr(c, "key_cache"):
            return [(c.key_cache[i], c.value_cache[i]) for i in range(self.L)]
        return [(c[i][0], c[i][1]) for i in range(self.L)]

    @torch.no_grad()
    def generate(self, n, T, seed, bs):
        g = torch.Generator(device=self.device).manual_seed(seed)
        start = self.tok.bos_token_id if self.tok.bos_token_id is not None else self.tok.eos_token_id
        out = []
        for i in range(0, n, bs):
            B = min(bs, n - i)
            ids = torch.full((B, 1), start, device=self.device, dtype=torch.long)
            cur, past = ids, None
            for _ in range(T - 1):
                o = self.model(cur, past_key_values=past, use_cache=True)
                past = o.past_key_values
                cur = torch.multinomial(torch.softmax(o.logits[:, -1].float(), -1), 1, generator=g)
                ids = torch.cat([ids, cur], 1)
            out.append(ids.cpu())
            print(f"  generated {i + B}/{n}", flush=True)
        return torch.cat(out).numpy()

    def orig_windows(self, n, T, seed=3):
        """The windows of the 2 December runs (exp_common.HFBackend.sequences)."""
        from datasets import load_dataset
        ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
        ids = self.tok("\n\n".join(t for t in ds["text"] if t.strip()), return_tensors="pt").input_ids[0]
        n_win = len(ids) // T
        pick = np.sort(np.random.default_rng(seed).choice(n_win, size=min(n, n_win), replace=False))
        return torch.stack([ids[i * T:(i + 1) * T] for i in pick]).numpy(), [(f"wikitext2/test-concat@{int(i) * T}", int(i) * T) for i in pick]


class Tiny:
    flatten = True

    def __init__(self, ckpt, tokpath, stream, starts):
        from tinyllama import TinyLlama, Tokenizer, windows
        self.m = TinyLlama(ckpt)
        self.tk = Tokenizer(tokpath, self.m.vocab_size) if tokpath else None
        self._windows, self.stream, self.starts = windows, stream, starts
        m = self.m
        self.L, self.H, self.d, self.vocab, self.max_len = m.n_layers, m.n_kv_heads, m.head_dim, m.vocab_size, m.seq_len
        self.device, self.name, self.n_params = "cpu", "stories260K", m.n_params

    def encode_batch(self, texts):
        return [self.tk.encode(t, bos=True) for t in texts]

    def kv(self, ids):
        _, c = self.m.forward(ids, want=("K", "V"))
        return list(zip(c["K"], c["V"]))

    @torch.no_grad()
    def generate(self, n, T, seed, bs):
        """Ancestral sampling from BOS with an explicit cache (the same arithmetic as TinyLlama.decode)."""
        m, g = self.m, torch.Generator().manual_seed(seed)
        ids = torch.full((n, 1), 1, dtype=torch.long)
        K, V = [None] * m.n_layers, [None] * m.n_layers
        for t in range(T - 1):
            x = m.emb[ids[:, -1]][:, None, :]
            for l in range(m.n_layers):
                q, _, k, v = m.qkv(l, m.rmsnorm(x, m.rms_att[l]), torch.tensor([t]))
                K[l] = k if K[l] is None else torch.cat([K[l], k], 2)
                V[l] = v if V[l] is None else torch.cat([V[l], v], 2)
                x = m._ffn(l, x + m.attend(q, K[l], V[l]) @ m.wo[l].T)
            lg = (m.rmsnorm(x, m.rms_final) @ m.wcls.T)[:, 0]
            ids = torch.cat([ids, torch.multinomial(torch.softmax(lg.double(), -1), 1, generator=g)], 1)
        chk, _ = m.forward(ids[:8], want=())                      # the cached steps must reproduce the full forward
        assert float((chk[:, -2] - lg[:8]).abs().max()) < 1e-3, "incremental generation does not match the forward pass"   # lg: logits at position T - 2
        return ids.numpy()

    def orig_windows(self, n, T, seed=3):
        stream, starts = np.load(self.stream), np.load(self.starts)
        w, _ = self._windows(stream, starts, T, n, seed)
        cand, nxt = [], 0                                       # the same candidate starts as tinyllama.windows
        for s in starts:
            if s >= nxt and s + T <= len(stream):
                cand.append(int(s)); nxt = s + T
        cand = np.asarray(cand)
        if n < len(cand):
            cand = np.sort(np.random.default_rng(seed).choice(cand, size=n, replace=False))
        assert len(cand) == len(w) and all(int(stream[c]) == int(w[i, 0]) for i, c in enumerate(cand[:50]))
        return w.numpy(), [(f"tinystories/valid-stream@{int(c)}", int(c)) for c in cand]


# ------------------------------------------------------------------------------------------------ streaming statistics
class Acc:
    """Streaming statistics of one source (keys or values) of one layer; channels C = kv heads * head_dim."""

    def __init__(self, C, T, dev, G, cross):
        z = lambda *s: torch.zeros(*s, dtype=torch.float64, device=dev)
        self.C, self.T, self.ref = C, T, None
        self.pw, self.pw0 = z(4, C), z(4, C)
        self.g1, self.g2, self.gn = z(G, C), z(G, C), z(G)
        self.sm1, self.sm2 = z(C), z(C)
        self.ac, self.ah, self.at = z(len(LAGS), C), z(len(LAGS), C), z(len(LAGS), C)
        self.blk, self.nblk = z(C, BLOCK, BLOCK), 0
        self.xtx = z(2, C, C) if cross else None
        self.xs, self.xn = z(2, C), [0, 0]
        self.err, self.hist, self.qn, self.bad = {}, {}, 0, {}
        self.n = 0

    def update(self, x4, grp, half, formats, which, flatten, tm):
        B, T, C = x4.shape[0], self.T, self.C
        x = x4.transpose(1, 2).reshape(B, T, C)
        if self.ref is None:
            self.ref = x.double().mean((0, 1))
        t0 = time.time()
        y = x.double() - self.ref
        y2 = y * y
        self.pw[0] += y.sum((0, 1)); self.pw[1] += y2.sum((0, 1)); self.pw[2] += (y2 * y).sum((0, 1)); self.pw[3] += (y2 * y2).sum((0, 1))
        y0 = y[:, 0]
        self.pw0[0] += y0.sum(0); self.pw0[1] += (y0 ** 2).sum(0); self.pw0[2] += (y0 ** 3).sum(0); self.pw0[3] += (y0 ** 4).sum(0)
        s1, s2 = y.sum(1), y2.sum(1)
        self.g1.index_add_(0, grp, s1); self.g2.index_add_(0, grp, s2)
        self.gn.index_add_(0, grp, torch.full((B,), float(T), dtype=torch.float64, device=y.device))
        sm = s1 / T
        self.sm1 += sm.sum(0); self.sm2 += (sm * sm).sum(0)
        del y2
        for i, lag in enumerate(LAGS):
            if lag < T:
                self.ac[i] += (y[:, :-lag] * y[:, lag:]).sum((0, 1))
                self.ah[i] += y[:, :-lag].sum((0, 1)); self.at[i] += y[:, lag:].sum((0, 1))
        nb = T // BLOCK
        if nb:
            yb = y[:, :nb * BLOCK].reshape(B * nb, BLOCK, C).permute(2, 1, 0)
            self.blk += yb @ yb.transpose(1, 2)
            self.nblk += B * nb
        if self.xtx is not None:
            yf = y.float()
            for h in (0, 1):
                msk = half == h
                if bool(msk.any()):
                    zf = yf[msk].reshape(-1, C)
                    self.xtx[h] += (zf.T @ zf).double(); self.xs[h] += y[msk].sum((0, 1)); self.xn[h] += int(msk.sum()) * T
        self.n += B * T
        tm["stats"] += time.time() - t0
        if formats:
            t0 = time.time()
            for f in list(formats):
                try:
                    q, codes, nlev = quantizers.with_codes(f, x4, which, flatten)
                except Exception as e:                                   # a format the device cannot run: do it on the CPU
                    try:
                        q, codes, nlev = quantizers.with_codes(f, x4.cpu(), which, flatten)
                        q = q.to(x4.device); codes = None if codes is None else codes.to(x4.device)
                    except Exception as e2:
                        print(f"!!! format {f} dropped: {type(e2).__name__}: {e2}", flush=True)
                        formats.remove(f); continue
                e = ((q - x4).double() ** 2).transpose(1, 2).reshape(B * T, C).sum(0)
                self.err[f] = e if f not in self.err else self.err[f] + e
                if codes is not None and 0 < nlev <= 256:
                    if not bool(torch.isfinite(codes).all()):          # a scale or offset outside the float16 range
                        self.bad[f] = self.bad.get(f, 0) + 1
                        continue
                    cc = codes.transpose(1, 2).reshape(-1, C).long()
                    idx = (cc + torch.arange(C, device=cc.device) * nlev).reshape(-1)
                    h = torch.bincount(idx, minlength=C * nlev).view(C, nlev).double()
                    self.hist[f] = h if f not in self.hist else self.hist[f] + h
            self.qn += B * T
            tm["quant"] += time.time() - t0


# ------------------------------------------------------------------------------------------------ entropy estimators (torch)
def vasicek_t(zs, m, ebrahimi=False):
    n = zs.shape[0]
    ar = torch.arange(n, device=zs.device)
    sp = (zs[(ar + m).clamp_max(n - 1)] - zs[(ar - m).clamp_min(0)]).clamp_min(1e-30)
    if not ebrahimi:
        return torch.log(sp * (n / (2.0 * m))).mean(0)
    i = ar + 1
    c = torch.where(i <= m, 1 + (i - 1) / m, torch.where(i >= n - m + 1, 1 + (n - i) / m, torch.full_like(i, 2.0, dtype=torch.float64))).to(zs.dtype)
    return torch.log(sp * (n / (c[:, None] * m))).mean(0)


def knn_t(zs, k=4, floor=None):
    """Kozachenko-Leonenko estimate from sorted columns. floor: per-element lower limit of the neighbour distance
    (half a float32 step of the stored value, in standardized units), so that values repeated five or more times
    (identical contexts) count as closer than the storage resolution instead of at distance zero."""
    n = zs.shape[0]
    best = None
    for j in range(k + 1):
        lft = torch.zeros_like(zs) if j == 0 else torch.full_like(zs, float("inf"))
        if j:
            lft[j:] = zs[j:] - zs[:-j]
        r = k - j
        rgt = torch.zeros_like(zs) if r == 0 else torch.full_like(zs, float("inf"))
        if r:
            rgt[:-r] = zs[r:] - zs[:-r]
        c = torch.maximum(lft, rgt)
        best = c if best is None else torch.minimum(best, c)
    return float(torch.special.digamma(torch.tensor(float(n))) - torch.special.digamma(torch.tensor(float(k)))) + math.log(2.0) \
        + torch.log((best if floor is None else torch.maximum(best, floor)).clamp_min(1e-300)).mean(0)


def hist_t(zs):
    n, cc = zs.shape
    d = 2 * 1.349 * n ** (-1.0 / 3)
    nb = int(math.ceil(24.0 / d))
    idx = ((zs + 12.0) / d).floor().clamp_(0, nb - 1).long() + torch.arange(cc, device=zs.device) * nb
    cnt = torch.bincount(idx.reshape(-1), minlength=cc * nb).view(cc, nb).double()
    p = cnt / n
    return -(torch.where(p > 0, p * torch.log(p.clamp_min(1e-300)), torch.zeros_like(p))).sum(1) + math.log(d) + ((cnt > 0).sum(1) - 1) / (2.0 * n)


def estimates(x, knn=True, lean=False):
    """x [n, cc] raw samples (any float dtype) -> dict of per-column tensors (lean: the Vasicek estimate only)."""
    x = x.double()
    mu, sd = x.mean(0), x.std(0, unbiased=False)
    zs = torch.sort((x - mu) / torch.where(sd > 0, sd, torch.ones_like(sd)), dim=0).values
    n = zs.shape[0]
    m = max(2, int(round(math.sqrt(n))))
    if lean:
        return dict(Hv=vasicek_t(zs, m))
    o = dict(Hv=vasicek_t(zs, m), He=vasicek_t(zs, m, True), Hh=hist_t(zs), mean=mu, sd=sd,
             distinct=((zs[1:] != zs[:-1]).sum(0) + 1).double() / n)
    if knn:
        xs = (zs * sd + mu).abs().clamp_min(1e-30)
        o["Hk"] = knn_t(zs, floor=torch.exp2(torch.floor(torch.log2(xs)) - 24) / torch.where(sd > 0, sd, torch.ones_like(sd)))
        del xs
    o["_zs"] = zs
    return o


def gauss_ref_impl(n):
    """cache_stats.gauss_ref: the reference of the 2 December runs (8 columns, seed 12345)."""
    m = max(2, int(round(math.sqrt(n))))
    g = np.random.default_rng(12345).standard_normal((n, 8))
    g = np.sort((g - g.mean(0)) / g.std(0), axis=0)
    hi = np.minimum(np.arange(n) + m, n - 1); lo = np.maximum(np.arange(n) - m, 0)
    return float(np.log(np.maximum(g[hi] - g[lo], 1e-30) * (n / (2.0 * m))).mean(0).mean())


# ------------------------------------------------------------------------------------------------ main
def main():
    import memcap
    memcap.apply()
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="Hugging Face id, or 'tiny' for the llama2.c checkpoint")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--corpora", default=os.path.join(HERE, "..", "data", "corpora"))
    ap.add_argument("--n_seqs", type=int, default=1024)
    ap.add_argument("--seq_len", type=int, default=512)
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--batch", type=int, default=0)
    ap.add_argument("--cap", type=int, default=131072, help="samples per channel kept for entropy estimation")
    ap.add_argument("--max_channels", type=int, default=16384, help="channels per source that get an entropy sample")
    ap.add_argument("--quant_seqs", type=int, default=512)
    ap.add_argument("--groups", type=int, default=16)
    ap.add_argument("--seed", type=int, default=20261211)
    ap.add_argument("--formats", nargs="*", default=FORMATS)
    ap.add_argument("--no_cross", action="store_true")
    ap.add_argument("--no_knn", action="store_true")
    ap.add_argument("--post_chunk", type=int, default=0)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--ckpt", default=None); ap.add_argument("--tok", default=None)
    ap.add_argument("--stream", default=None); ap.add_argument("--starts", default=None)
    a = ap.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    os.makedirs(a.out, exist_ok=True)
    if os.path.exists(os.path.join(a.out, "done.json")):
        print("already done:", a.out); return
    t_start = time.time()
    tm = dict(load=0.0, data=0.0, forward=0.0, stats=0.0, quant=0.0, sample=0.0, post=0.0)
    dev = "cpu" if a.model == "tiny" else a.device
    cuda = dev.startswith("cuda")
    sync = (lambda: torch.cuda.synchronize(dev)) if cuda else (lambda: None)

    be = Tiny(a.ckpt, a.tok, a.stream, a.starts) if a.model == "tiny" else HF(a.model, a.dtype, dev)
    if a.model == "tiny":
        dev = "cpu"
    L, H, d, T = be.L, be.H, be.d, a.seq_len
    C = H * d
    if be.max_len and T > be.max_len:
        raise SystemExit(f"{a.model}: {T} tokens exceed the model's context window of {be.max_len}")
    tm["load"] = time.time() - t_start

    # ---- sequences
    t0 = time.time()
    if a.dataset in ("wikitext2_orig", "tinystories_stream"):
        seqs, meta = be.orig_windows(a.n_seqs, T)
    elif a.dataset == "generated":
        seqs = be.generate(a.n_seqs, T, a.seed, int(min(256 if be.n_params < 2e9 else 128, max(8, 12e9 / (2 * be.L * be.H * be.d * T * 4)))))   # cache of a batch <= 12 GB
        meta = [(f"generated:{i}", 0) for i in range(len(seqs))]
    else:
        seqs, meta = text_sources.get_sequences(a.dataset, be.encode_batch, a.n_seqs, T, a.seed, a.corpora)
    seqs = torch.as_tensor(np.asarray(seqs), dtype=torch.long)
    N = seqs.shape[0]
    if N == 0:
        raise SystemExit("no sequences")
    docs = [m_[0] for m_ in meta]
    grp_np = np.array([zlib.crc32(s.encode()) % a.groups for s in docs])
    half_np = np.array([(zlib.crc32(s.encode()) >> 8) & 1 for s in docs])
    tm["data"] = time.time() - t0
    print(f"{be.name} on {a.dataset}: {N} sequences x {T} tokens from {len(set(docs))} documents; {L} layers x {C} channels per source; "
          f"load {tm['load']:.0f}s, data {tm['data']:.0f}s", flush=True)

    # ---- sampling plan: nested samples of at most `cap` values per channel
    snaps = [s for s in SNAPSHOTS if s < N] + [N]
    m_of = {S: min(T, max(1, a.cap // S)) for S in snaps}
    seq_m = np.array([m_of[min(x for x in snaps if x > s)] for s in range(N)])
    row0 = np.concatenate([[0], np.cumsum(seq_m)])
    rng = np.random.default_rng(a.seed + 1)
    perms = [rng.permutation(T)[:seq_m[s]] for s in range(N)]
    row_pos = np.concatenate(perms)
    row_seq = np.repeat(np.arange(N), seq_m)
    row_rank = np.concatenate([np.arange(k) for k in seq_m])
    n_rows = int(row0[-1])
    per_layer = C if L * C <= a.max_channels else max(1, a.max_channels // L)
    sub = [np.arange(C) if per_layer == C else np.sort(np.random.default_rng(a.seed + 2 + l).choice(C, per_layer, replace=False)) for l in range(L)]
    cols = np.concatenate([l * C + sub[l] for l in range(L)])
    n_sub = len(cols)
    mm = {w: np.lib.format.open_memmap(os.path.join(a.out, f"sample_{w}.npy"), mode="w+", dtype=np.float32, shape=(n_rows, n_sub)) for w in "KV"}
    sub_t = [torch.as_tensor(s_, device=dev) for s_ in sub]

    B0 = a.batch or (64 if be.n_params < 3e8 else 48 if be.n_params < 1e9 else 32 if be.n_params < 2.5e9 else 16)
    B0 = max(1, int(B0 * 512 / T)) if T > 512 else B0
    manifest = dict(model=be.name, dataset=a.dataset, dtype=a.dtype, device=str(dev), n_seqs=int(N), seq_len=T, n_layers=L,
                    n_kv_heads=H, head_dim=d, flatten_heads=be.flatten, n_params=int(be.n_params), seed=a.seed, snapshots=snaps,
                    positions_per_sequence={str(k): int(v) for k, v in m_of.items()}, cap=a.cap, lags=list(LAGS), block=BLOCK,
                    formats=list(a.formats), quant_seqs=min(a.quant_seqs, N), groups=a.groups, batch=B0,
                    sampled_channels=int(n_sub), channels_per_source=int(L * C), n_documents=len(set(docs)),
                    tokens_sha256=hashlib.sha256(seqs.numpy().tobytes()).hexdigest(),
                    code_sha256=hashlib.sha256(open(os.path.abspath(__file__), "rb").read()).hexdigest(),
                    torch=torch.__version__, argv=sys.argv, started=time.strftime("%Y-%m-%dT%H:%M:%S%z"))
    json.dump(dict(manifest, sequences=[dict(doc=m_[0], offset=int(m_[1]), group=int(g_), half=int(h_)) for m_, g_, h_ in zip(meta, grp_np, half_np)]),
              open(os.path.join(a.out, "manifest.json"), "w"))
    np.savez(os.path.join(a.out, "rows.npz"), row_seq=row_seq.astype(np.int32), row_pos=row_pos.astype(np.int16), row_rank=row_rank.astype(np.int16),
             cols=cols.astype(np.int64), tokens=seqs.numpy().astype(np.int32))

    acc = {w: [Acc(C, T, dev, a.groups, not a.no_cross) for _ in range(L)] for w in "KV"}
    formats = list(a.formats)
    grp_t, half_t = torch.as_tensor(grp_np, device=dev), torch.as_tensor(half_np, device=dev)

    def save_snapshot(S):
        o = dict(n=np.int64(S * T), n_seqs=np.int64(S))
        for w in "KV":
            o[f"{w}_ref"] = torch.cat([x.ref for x in acc[w]]).cpu().numpy()
            o[f"{w}_pw"] = torch.cat([x.pw for x in acc[w]], 1).cpu().numpy()
            o[f"{w}_pw0"] = torch.cat([x.pw0 for x in acc[w]], 1).cpu().numpy()
            o[f"{w}_sm1"] = torch.cat([x.sm1 for x in acc[w]]).cpu().numpy(); o[f"{w}_sm2"] = torch.cat([x.sm2 for x in acc[w]]).cpu().numpy()
            o[f"{w}_ac"] = torch.cat([x.ac for x in acc[w]], 1).cpu().numpy()
            o[f"{w}_ah"] = torch.cat([x.ah for x in acc[w]], 1).cpu().numpy(); o[f"{w}_at"] = torch.cat([x.at for x in acc[w]], 1).cpu().numpy()
        np.savez(os.path.join(a.out, f"snap_{S}.npz"), **o)

    # ---- streaming pass
    done, t_pass = 0, time.time()
    bounds = snaps
    while done < N:
        nxt = min(b for b in bounds if b > done)
        b = min(done + B0, nxt)
        ids = seqs[done:b]
        t0 = time.time()
        kv = be.kv(ids)
        sync(); tm["forward"] += time.time() - t0
        do_q = formats if done < a.quant_seqs else None
        m = int(seq_m[done])
        pos = torch.as_tensor(row_pos[row0[done]:row0[b]].reshape(b - done, m), device=dev)
        ar = torch.arange(b - done, device=dev)[:, None]
        parts = {"K": [], "V": []}
        for l in range(L):
            for w, x4 in zip("KV", kv[l]):
                x4 = x4.float()
                acc[w][l].update(x4, grp_t[done:b], half_t[done:b], do_q, "k" if w == "K" else "v", be.flatten, tm)
                t0 = time.time()
                x = x4.transpose(1, 2).reshape(b - done, T, C)
                parts[w].append(x[ar, pos][:, :, sub_t[l]].reshape((b - done) * m, -1))
                tm["sample"] += time.time() - t0
        t0 = time.time()
        for w in "KV":
            mm[w][row0[done]:row0[b]] = torch.cat(parts[w], 1).cpu().numpy()
        del kv, parts
        sync(); tm["sample"] += time.time() - t0
        done = b
        if done in snaps:
            save_snapshot(done)
        el = time.time() - t_pass
        json.dump(dict(done=done, n=N, tokens_per_s=done * T / el, elapsed_s=time.time() - t_start, timing=tm),
                  open(os.path.join(a.out, "progress.json"), "w"))
        if done in snaps or done % (B0 * 8) < B0:
            print(f"  {done}/{N} sequences, {done * T / el:.0f} tokens/s (forward {tm['forward']:.0f}s, stats {tm['stats']:.0f}s, "
                  f"quant {tm['quant']:.0f}s, sample {tm['sample']:.0f}s)", flush=True)
    for w in "KV":
        mm[w].flush()
    pass_s = time.time() - t_pass
    peak = torch.cuda.max_memory_allocated(dev) / 2 ** 30 if cuda else 0.0

    # ---- moments, time structure, quantization
    t0 = time.time()
    o = dict(gn=acc["K"][0].gn.cpu().numpy(), n=np.int64(N * T), nblk=np.int64(acc["K"][0].nblk))
    q = {}
    cross = {}
    S_sh = (N, H, T, d)
    for w in "KV":
        A = acc[w]
        o[f"{w}_ref"] = torch.cat([x.ref for x in A]).cpu().numpy()
        for k in ("pw", "pw0", "g1", "g2", "ac", "ah", "at"):
            o[f"{w}_{k}"] = torch.cat([getattr(x, k) for x in A], 1).cpu().numpy()
        for k in ("sm1", "sm2"):
            o[f"{w}_{k}"] = torch.cat([getattr(x, k) for x in A]).cpu().numpy()
        eig, bdiag = [], []
        for x in A:
            mu = x.pw[0] / x.n
            cov = x.blk / max(x.nblk, 1) - (mu * mu)[:, None, None]
            eig.append(torch.linalg.eigvalsh(cov).float().cpu()); bdiag.append(torch.diagonal(cov, dim1=1, dim2=2).float().cpu())
        o[f"{w}_blk_eig"] = torch.cat(eig).numpy(); o[f"{w}_blk_diag"] = torch.cat(bdiag).numpy()
        for f in formats:
            if f not in A[0].err:
                continue
            q[f"{w}|{f}|D"] = (torch.cat([x.err[f] for x in A]) / max(A[0].qn, 1)).cpu().numpy()
            q[f"{w}|{f}|nonfinite_batches"] = np.array([x.bad.get(f, 0) for x in A])
            if all(f in x.hist for x in A):
                ent = []
                for x in A:
                    h = x.hist[f]; tot = h.sum(1, keepdim=True)
                    p = h / tot
                    ent.append((-(torch.where(p > 0, p * torch.log2(p.clamp_min(1e-300)), torch.zeros_like(p))).sum(1)
                                + ((h > 0).sum(1) - 1) / (2 * tot[:, 0]) / LN2).cpu())
                q[f"{w}|{f}|H"] = torch.cat(ent).numpy()
            which = "k" if w == "K" else "v"
            q[f"{w}|{f}|bits"] = np.array([quantizers.stored_bits(f, S_sh, which, be.flatten), quantizers.parse(f)["bits_payload"]])
        if A[0].xtx is not None:
            ev, evc, gh, gi, gl, cw, cx = [], [], [], [], [], [], []
            blk_d = C if be.flatten else d
            for x in A:
                covs = []
                for h in (0, 1):
                    n_h = max(x.xn[h], 1); m_h = x.xs[h] / n_h
                    covs.append(x.xtx[h] / n_h - m_h[:, None] * m_h[None, :])
                tot = (covs[0] * x.xn[0] + covs[1] * x.xn[1]) / max(x.xn[0] + x.xn[1], 1)
                sdv = torch.sqrt(torch.diagonal(tot).clamp_min(1e-30))
                cor = tot / (sdv[:, None] * sdv[None, :])
                ev.append(torch.linalg.eigvalsh(tot).float().cpu()); evc.append(torch.linalg.eigvalsh(cor).float().cpu())
                same = torch.zeros(C, C, dtype=torch.bool, device=tot.device)
                for b0 in range(0, C, blk_d):
                    same[b0:b0 + blk_d, b0:b0 + blk_d] = True
                off = ~torch.eye(C, dtype=torch.bool, device=tot.device)
                cw.append(float(cor.abs()[same & off].mean()) if bool((same & off).any()) else float("nan"))
                cx.append(float(cor.abs()[~same].mean()) if bool((~same).any()) else float("nan"))
                lg = lambda v: torch.log2(v.clamp_min(1e-30)).mean()
                g_h, g_i = [], []
                for b0 in range(0, C, blk_d):
                    c0, c1 = covs[0][b0:b0 + blk_d, b0:b0 + blk_d], covs[1][b0:b0 + blk_d, b0:b0 + blk_d]
                    wv, U = torch.linalg.eigh(c0)
                    g_h.append(float(0.5 * (lg(torch.diagonal(c1)) - lg(torch.diagonal(U.T @ c1 @ U)))))
                    g_i.append(float(0.5 * (lg(torch.diagonal(c0)) - lg(wv))))
                gh.append(g_h); gi.append(g_i)
                wv, U = torch.linalg.eigh(covs[0])
                gl.append(float(0.5 * (lg(torch.diagonal(covs[1])) - lg(torch.diagonal(U.T @ covs[1] @ U)))))
            cross[f"{w}_eig_cov"] = torch.stack(ev).numpy(); cross[f"{w}_eig_cor"] = torch.stack(evc).numpy()
            cross[f"{w}_klt_gain_head_heldout"] = np.array(gh); cross[f"{w}_klt_gain_head_insample"] = np.array(gi)
            cross[f"{w}_klt_gain_layer_heldout"] = np.array(gl)
            cross[f"{w}_abs_corr_within_head"] = np.array(cw); cross[f"{w}_abs_corr_across_heads"] = np.array(cx)
            cross["halves_n"] = np.array(A[0].xn)
    np.savez(os.path.join(a.out, "moments.npz"), **o)
    np.savez(os.path.join(a.out, "quant.npz"), **q)
    if cross:
        np.savez(os.path.join(a.out, "cross.npz"), **cross)
    del acc
    be.model = be.base = None                                  # free the weights before the sorting-heavy part
    if cuda:
        torch.cuda.empty_cache()
    print(f"moments, quant, cross written ({time.time() - t0:.0f}s); entropy estimation on {n_sub} channels x {len(snaps)} snapshots", flush=True)

    # ---- entropy estimation on the bounded samples
    snap_n = [int(S * m_of[S]) for S in snaps]
    full = max([i for i, S in enumerate(snaps) if m_of[S] == T], default=0)          # largest snapshot with every position
    jk_snaps = sorted({full, len(snaps) - 1})
    gen = torch.Generator(device="cpu").manual_seed(12345)
    ref = {k: [] for k in ("Hv", "He", "Hh", "Hk")}
    ref_impl = []
    for n_ in snap_n:
        g = torch.randn(n_, 64, generator=gen, dtype=torch.float64).to(dev)
        e = estimates(g, not a.no_knn)
        for k in ref:
            ref[k].append(float(e[k].mean()) if k in e else float("nan"))
        ref_impl.append(gauss_ref_impl(n_))
        del g, e
    row_seq_t, row_rank_t, row_pos_t = (torch.as_tensor(v, device=dev) for v in (row_seq, row_rank, row_pos))
    row_grp_t = grp_t[row_seq_t]
    masks = [torch.nonzero((row_seq_t < S) & (row_rank_t < m_of[S]))[:, 0] for S in snaps]
    ent = {}
    cc = a.post_chunk or (1024 if cuda else 128)
    ex_cols = np.sort(np.random.default_rng(a.seed + 7).choice(n_sub, min(16, n_sub), replace=False))
    examples = {}
    for w in "KV":
        res = {k: np.full((len(snaps), n_sub), np.nan, np.float32) for k in ("Hv", "He", "Hh", "Hk", "distinct")}
        res["mean"] = np.zeros((len(snaps), n_sub)); res["sd"] = np.zeros((len(snaps), n_sub))
        res["q"] = np.zeros((len(jk_snaps), n_sub, len(QPROBS)), np.float32)
        res["Hv_jack"] = np.zeros((len(jk_snaps), a.groups, n_sub), np.float32)
        for k in ("Hv", "He", "Hh", "Hk", "distinct"):
            res[k + "_excl0"] = np.full(n_sub, np.nan, np.float32)
        res["sd_excl0"] = np.zeros(n_sub); res["mean_excl0"] = np.zeros(n_sub)
        arr = np.load(os.path.join(a.out, f"sample_{w}.npy"), mmap_mode="r")
        for c0 in range(0, n_sub, cc):
            x = torch.as_tensor(np.ascontiguousarray(arr[:, c0:c0 + cc]), device=dev)
            for i, S in enumerate(snaps):
                e = estimates(x[masks[i]], not a.no_knn)
                for k in ("Hv", "He", "Hh", "Hk", "distinct", "mean", "sd"):
                    if k in e:
                        res[k][i, c0:c0 + cc] = e[k].cpu().numpy()
                if i in jk_snaps:
                    j = jk_snaps.index(i)
                    zs, n_ = e["_zs"], e["_zs"].shape[0]
                    qi = torch.as_tensor([int(round(p * (n_ - 1))) for p in QPROBS], device=dev)
                    res["q"][j, c0:c0 + cc] = (zs[qi] * e["sd"] + e["mean"]).T.float().cpu().numpy()
                    gsel = row_grp_t[masks[i]]
                    for g_ in range(a.groups):
                        keep = masks[i][gsel != g_]
                        if len(keep) > 16:
                            res["Hv_jack"][j, g_, c0:c0 + cc] = estimates(x[keep], lean=True)["Hv"].float().cpu().numpy()
                del e
            keep = masks[full][row_pos_t[masks[full]] >= 1]
            e = estimates(x[keep], not a.no_knn)
            for k in ("Hv", "He", "Hh", "Hk", "distinct", "sd", "mean"):
                if k in e:
                    res[k + "_excl0"][c0:c0 + cc] = e[k].cpu().numpy()
            del x, e
        examples[f"{w}_cols"] = cols[ex_cols]; examples[f"{w}_x"] = np.ascontiguousarray(arr[:, ex_cols])
        for k, v in res.items():
            ent[f"{w}_{k}"] = v
        del arr
    g = torch.randn(int(len(keep)), 64, generator=gen, dtype=torch.float64).to(dev)
    e = estimates(g, not a.no_knn)
    ent.update({f"ref_{k}_excl0": np.float64(e[k].mean().cpu()) for k in ("Hv", "He", "Hh", "Hk") if k in e})
    ent["ref_impl_excl0"] = np.float64(gauss_ref_impl(int(len(keep))))
    del g, e
    ent.update(cols=cols, snapshots=np.array(snaps), snap_n=np.array(snap_n), jack_snapshots=np.array(jk_snaps), full_snapshot=np.int64(full),
               ref_Hv=np.array(ref["Hv"]), ref_He=np.array(ref["He"]), ref_Hh=np.array(ref["Hh"]), ref_Hk=np.array(ref["Hk"]),
               ref_impl=np.array(ref_impl), qprobs=np.array(QPROBS), n_excl0=np.int64(len(keep)))
    np.savez(os.path.join(a.out, "entropy.npz"), **ent)
    np.savez(os.path.join(a.out, "examples.npz"), **examples)
    for w in "KV":
        os.remove(os.path.join(a.out, f"sample_{w}.npy"))
    tm["post"] = time.time() - t0
    fin = dict(manifest, finished=time.strftime("%Y-%m-%dT%H:%M:%S%z"), elapsed_s=time.time() - t_start, pass_s=pass_s,
               tokens_per_s=N * T / pass_s, timing=tm, peak_gpu_gib=peak,
               peak_rss_gib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20, formats_run=formats)
    json.dump(fin, open(os.path.join(a.out, "done.json"), "w"), indent=1)
    print(f"done in {time.time() - t_start:.0f}s: {N * T / pass_s:.0f} tokens/s in the pass, post {tm['post']:.0f}s, peak GPU {peak:.1f} GiB -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
