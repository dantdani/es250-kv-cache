"""
Predictive divergence under cache compression on many independent contexts, batched (11 December 2026).

For each sequence and each cut c (number of cached tokens), with identical token histories in both arms:
  one-time    reference p: the decode step of token c reading the exact cache of positions < c;
              test q: the same step reading the cache compressed once and reconstructed (formats of
              companion/quantizers.py; "@k" / "@v" compress keys only / values only)
  persistent  (per-token formats, first --kept_n sequences) one teacher-forced forward in which every layer at
              every position reads compressed keys and values; compared with the exact forward at all positions
  generation  (first --gen_n sequences) greedy continuation of a 64-token prompt with the cache kept compressed,
              against greedy continuation with the exact cache: token sequences are saved
  precision   (--compare_dtype) the exact-cache decode step of the same model loaded in another floating-point
              type, against the reference: what inference rounding alone costs
Per context: KL(p||q) in bits, total variation, top-1 agreement, entropy of p, and the negative log2 likelihood
of the token that actually came next under p and under q. Quantizers always run in float32.

Outputs in --out: chunks/<i>.npz per batch (written atomically; a rerun resumes), then oneshot.npz, kept.npz,
gen.npz, precision.npz and meta.json.

  python pred_stream.py --model Qwen/Qwen2.5-0.5B --dataset fineweb_edu --n_seqs 1024 --cuts 128 256 512 1024 2048 \
         --device cuda:0 --out ../results/pred/qwen05b/fineweb_edu_2k
"""
import argparse, glob, inspect, json, math, os, sys, time
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "companion"))
import quantizers
import text_sources
from stream_stats import HF

LN2 = math.log(2.0)
ONESHOT = [f"int:{b}:32" for b in range(1, 9)] + ["fp16", "fp8", "mxfp4", "e2m1:16", "int:4:32:per_token", "int:8:32:per_token",
                                                    "pow2:4:8:per_token", "pow2:8:8:per_token"] \
    + [f"int:{b}:32@{p}" for b in (2, 4, 6, 8) for p in "kv"]
KEPT = ["pow2:8:8:per_token", "pow2:4:8:per_token", "int:8:32:per_token", "int:4:32:per_token"]
MET = ("kl", "tv", "top1", "nll_q")


def metrics(lp, lq, nxt):
    a = torch.log_softmax(lp.double(), -1); b = torch.log_softmax(lq.double(), -1)
    p = a.exp()
    kl = (p * (a - b)).sum(-1).clamp_min(0) / LN2
    tv = 0.5 * (p - b.exp()).abs().sum(-1)
    top1 = (a.argmax(-1) == b.argmax(-1)).double()
    nllp = -a.gather(-1, nxt[..., None])[..., 0] / LN2
    nllq = -b.gather(-1, nxt[..., None])[..., 0] / LN2
    return kl, tv, top1, nllq, nllp, -(p * a).sum(-1) / LN2


def split_cfg(c):
    cfg, _, part = c.partition("@")
    return cfg, {"": "both", "k": "k", "v": "v"}[part]


def main():
    import memcap
    memcap.apply()
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--dataset", default="fineweb_edu")
    ap.add_argument("--corpora", default=os.path.join(HERE, "..", "data", "corpora"))
    ap.add_argument("--n_seqs", type=int, default=1024)
    ap.add_argument("--cuts", type=int, nargs="+", default=[128, 256, 512, 1024, 2048])
    ap.add_argument("--configs", nargs="*", default=ONESHOT)
    ap.add_argument("--kept", nargs="*", default=KEPT)
    ap.add_argument("--kept_n", type=int, default=256)
    ap.add_argument("--gen_n", type=int, default=256)
    ap.add_argument("--gen_len", type=int, default=128)
    ap.add_argument("--compare_dtype", nargs="*", default=[])
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--batch", type=int, default=0)
    ap.add_argument("--seed", type=int, default=20261211)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    os.makedirs(os.path.join(a.out, "chunks"), exist_ok=True)
    if os.path.exists(os.path.join(a.out, "meta.json")):
        print("already done:", a.out); return
    from transformers import DynamicCache
    t_start = time.time()
    dev = a.device
    be = HF(a.model, a.dtype, dev)
    model, L = be.model, be.L
    cuts = sorted(a.cuts)
    T = cuts[-1] + 2
    if be.max_len and T > be.max_len:
        raise SystemExit(f"{a.model}: needs {T} tokens, context window is {be.max_len}")
    seqs, meta = text_sources.get_sequences(a.dataset, be.encode_batch, a.n_seqs, T, a.seed, a.corpora)
    seqs = torch.as_tensor(np.asarray(seqs), dtype=torch.long)
    N = seqs.shape[0]
    B = a.batch or (16 if be.L * be.H * be.d <= 12000 else 8)
    if T > 4500:
        B = 1 if T > 9000 or be.n_params > 2.5e9 else 2
    arg = "cache" if "cache" in inspect.signature(model.forward).parameters else "past_key_values"
    parsed = {c: split_cfg(c) for c in a.configs}
    fns = {c: quantizers.make(cfg, part, False)[0] for c, (cfg, part) in parsed.items()}
    kfns = {c: quantizers.make(c, "both", False)[0] for c in a.kept}
    mdt = getattr(torch, a.dtype)
    others = {dt: HF(a.model, dt, dev) for dt in a.compare_dtype}
    print(f"{be.name} [{a.dtype}] on {a.dataset}: {N} sequences x {T} tokens from {len(set(m[0] for m in meta))} documents, cuts {cuts}, "
          f"batch {B}, {len(fns)} one-time configs, {len(kfns)} persistent; load+data {time.time() - t_start:.0f}s", flush=True)

    class QC(DynamicCache):
        def setup(self, fn):
            self.fn = fn
            return self

        def update(self, key_states, value_states, layer_idx, *args, **kwargs):
            k, v = super().update(key_states, value_states, layer_idx, *args, **kwargs)
            if self.fn is None:
                return k, v
            kq, vq = self.fn(k.float(), v.float())
            return kq.to(k.dtype), vq.to(v.dtype)

    @torch.no_grad()
    def step(m, tok, pos, K, V):
        c = DynamicCache()
        for i, (k, v) in enumerate(zip(K, V)):
            c.update(k, v, i)
        Bn = tok.shape[0]
        return m(tok.view(Bn, 1), position_ids=torch.full((Bn, 1), pos, device=dev), use_cache=True, **{arg: c}).logits[:, -1]

    @torch.no_grad()
    def full(ids, cache=None):
        kw = {arg: cache} if cache is not None else {}
        return model(ids, use_cache=cache is not None, **kw).logits

    @torch.no_grad()
    def greedy(prompt, fn, G):
        cache = QC().setup(fn)
        cur, out = prompt, []
        for _ in range(G):
            o = model(cur, use_cache=True, **{arg: cache})
            cache = o.past_key_values if hasattr(o, "past_key_values") and o.past_key_values is not None else cache
            cur = o.logits[:, -1].argmax(-1, keepdim=True)
            out.append(cur)
        return torch.cat(out, 1)

    kept_ok, ref_check, ident_check = bool(kfns), 0.0, None
    for ci, s0 in enumerate(range(0, N, B)):
        path = os.path.join(a.out, "chunks", f"{ci:05d}.npz")
        if os.path.exists(path):
            continue
        t0 = time.time()
        ids = seqs[s0:s0 + B].to(dev)
        Bn = ids.shape[0]
        o = {}
        with torch.no_grad():
            kv = be.kv(ids[:, :cuts[-1]])
            kv2 = {dt: ob.kv(ids[:, :cuts[-1]]) for dt, ob in others.items()}
        res = {m: np.zeros((Bn, len(cuts), len(fns))) for m in MET}
        res.update(mse_k=np.zeros((Bn, len(cuts), len(fns))), mse_v=np.zeros((Bn, len(cuts), len(fns))))
        ref = {m: np.zeros((Bn, len(cuts))) for m in ("nll_p", "H_p", "var_k", "var_v")}
        prec = {dt: {m: np.zeros((Bn, len(cuts))) for m in MET} for dt in others}
        for qi, cut in enumerate(cuts):
            Kc, Vc = [k[:, :, :cut] for k, _ in kv], [v[:, :, :cut] for _, v in kv]
            tok, nxt = ids[:, cut], ids[:, cut + 1]
            lp = step(model, tok, cut, Kc, Vc)
            Ks, Vs = torch.cat(Kc, 0).float(), torch.cat(Vc, 0).float()
            ref["var_k"][:, qi] = Ks.reshape(L, Bn, -1).var(2).mean(0).cpu().numpy(); ref["var_v"][:, qi] = Vs.reshape(L, Bn, -1).var(2).mean(0).cpu().numpy()
            for j, (c, fn) in enumerate(fns.items()):
                Kq, Vq = fn(Ks, Vs)
                lq = step(model, tok, cut, list(Kq.to(mdt).split(Bn, 0)), list(Vq.to(mdt).split(Bn, 0)))
                kl, tv, top1, nllq, nllp, Hp = metrics(lp, lq, nxt)
                for m, v in zip(MET, (kl, tv, top1, nllq)):
                    res[m][:, qi, j] = v.cpu().numpy()
                res["mse_k"][:, qi, j] = (Kq - Ks).pow_(2).reshape(L, Bn, -1).mean(2, dtype=torch.float64).mean(0).cpu().numpy()
                res["mse_v"][:, qi, j] = (Vq - Vs).pow_(2).reshape(L, Bn, -1).mean(2, dtype=torch.float64).mean(0).cpu().numpy()
                del Kq, Vq, lq
            ref["nll_p"][:, qi] = nllp.cpu().numpy(); ref["H_p"][:, qi] = Hp.cpu().numpy()
            for dt, ob in others.items():
                l2 = step(ob.model, tok, cut, [k[:, :, :cut] for k, _ in kv2[dt]], [v[:, :, :cut] for _, v in kv2[dt]])
                for m, v in zip(MET, metrics(lp, l2.float(), nxt)[:4]):
                    prec[dt][m][:, qi] = v.cpu().numpy()
            del Ks, Vs, Kc, Vc
        del kv, kv2
        o.update({f"one_{m}": v for m, v in res.items()}); o.update({f"ref_{m}": v for m, v in ref.items()})
        for dt in others:
            o.update({f"prec_{dt}_{m}": v for m, v in prec[dt].items()})
        # ---- persistent compression, teacher forced, all positions
        nk = max(0, min(Bn, a.kept_n - s0)) if kept_ok else 0
        if nk:
            try:
                kb = max(1, min(nk, 4 if be.vocab < 60000 else 2)) if T <= 4500 else 1
                acc = {f"kept_{m}": np.zeros((nk, len(kfns), T - 1), np.float32) for m in MET}
                acc["kept_nll_p"] = np.zeros((nk, T - 1), np.float32); acc["kept_H_p"] = np.zeros((nk, T - 1), np.float32)
                for i in range(0, nk, kb):
                    x = ids[i:i + kb]
                    lref = full(x)
                    if ident_check is None:
                        ident_check = float((full(x, QC().setup(None)) - lref).abs().max())
                        print(f"  check: persistent pass with the identity quantizer vs plain forward, max |dlogit| = {ident_check:.1e}", flush=True)
                        assert ident_check < 1e-2 or a.dtype != "float32"
                    for j, (c, fn) in enumerate(kfns.items()):
                        lq = full(x, QC().setup(fn))
                        for p0 in range(0, T - 1, 256):
                            sl = slice(p0, min(p0 + 256, T - 1))
                            kl, tv, top1, nllq, nllp, Hp = metrics(lref[:, sl], lq[:, sl], x[:, 1:][:, sl])
                            for m, v in zip(MET, (kl, tv, top1, nllq)):
                                acc[f"kept_{m}"][i:i + kb, j, sl] = v.cpu().numpy()
                            if j == 0:
                                acc["kept_nll_p"][i:i + kb, sl] = nllp.cpu().numpy(); acc["kept_H_p"][i:i + kb, sl] = Hp.cpu().numpy()
                        del lq
                    del lref
                o.update(acc)
            except Exception as e:
                kept_ok = False
                print(f"!!! persistent mode disabled: {type(e).__name__}: {str(e)[:300]}", flush=True)
                torch.cuda.empty_cache() if dev.startswith("cuda") else None
        # ---- greedy continuation with the cache kept compressed
        ng = max(0, min(Bn, a.gen_n - s0)) if kept_ok else 0
        if ng and be.max_len and 64 + a.gen_len <= be.max_len:
            try:
                prompt = ids[:ng, :64]
                o["gen_exact"] = greedy(prompt, None, a.gen_len).cpu().numpy().astype(np.int32)
                o["gen_kept"] = np.stack([greedy(prompt, fn, a.gen_len).cpu().numpy().astype(np.int32) for fn in kfns.values()], 1)
            except Exception as e:
                print(f"!!! generation skipped: {type(e).__name__}: {str(e)[:300]}", flush=True)
        o["seq"] = np.arange(s0, s0 + Bn)
        tmp = path + ".tmp.npz"
        np.savez(tmp, **o)
        os.replace(tmp, path)
        print(f"  {min(s0 + B, N)}/{N} sequences, batch {time.time() - t0:.0f}s, elapsed {time.time() - t_start:.0f}s", flush=True)

    # ---- merge
    files = sorted(glob.glob(os.path.join(a.out, "chunks", "[0-9]*.npz")))
    zs = [np.load(f) for f in files]
    cat = lambda pre: {k: np.concatenate([z[k] for z in zs if k in z.files]) for k in sorted({k for z in zs for k in z.files}) if k.startswith(pre)}
    common = dict(cuts=np.array(cuts), configs=np.array(list(fns)), seq=np.concatenate([z["seq"] for z in zs]))
    bits = np.array([[quantizers.stored_bits(cfg, (1, be.H, 2048, be.d), "k", False) if part in ("both", "k") else 16.0,
                      quantizers.stored_bits(cfg, (1, be.H, 2048, be.d), "v", False) if part in ("both", "v") else 16.0] for cfg, part in parsed.values()])
    np.savez(os.path.join(a.out, "oneshot.npz"), bits_kv=bits, **common, **cat("one_"), **cat("ref_"))
    if cat("kept_"):
        np.savez(os.path.join(a.out, "kept.npz"), cuts=np.array(cuts), kept=np.array(list(kfns)),
                 kept_bits=np.array([quantizers.stored_bits(c, (1, be.H, 2048, be.d), "k", False) for c in kfns]), **cat("kept_"))
    if cat("gen_"):
        np.savez(os.path.join(a.out, "gen.npz"), kept=np.array(list(kfns)), **cat("gen_"))
    if cat("prec_"):
        np.savez(os.path.join(a.out, "precision.npz"), cuts=np.array(cuts), dtypes=np.array(list(others)), **cat("prec_"))
    peak = torch.cuda.max_memory_allocated(dev) / 2 ** 30 if dev.startswith("cuda") else 0.0
    json.dump(dict(model=be.name, dtype=a.dtype, dataset=a.dataset, n_seqs=int(N), seq_len=T, cuts=cuts, configs=list(fns), kept=list(kfns),
                   kept_ran=bool(cat("kept_")), compare_dtype=a.compare_dtype, batch=B, seed=a.seed, n_documents=len(set(m[0] for m in meta)),
                   identity_check_max_abs_logit_diff=ident_check, elapsed_s=time.time() - t_start, peak_gpu_gib=peak, torch=torch.__version__,
                   sequences=[dict(doc=m[0], offset=int(m[1])) for m in meta], argv=sys.argv,
                   finished=time.strftime("%Y-%m-%dT%H:%M:%S%z")), open(os.path.join(a.out, "meta.json"), "w"))
    print(f"done in {time.time() - t_start:.0f}s -> {a.out}; peak GPU {peak:.1f} GiB", flush=True)


if __name__ == "__main__":
    main()
