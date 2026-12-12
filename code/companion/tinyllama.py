"""
Karpathy's llama2.c checkpoints (stories260K etc.) in PyTorch, with an explicit KV cache.

The forward pass follows run.c line by line: pre-norm RMSNorm (eps 1e-5), RoPE applied to q and k
(the cache holds the rotated keys), grouped-query attention (head h reads key/value head h // kv_mul),
SwiGLU feed-forward, tied classifier. Tensors use the layout [batch, heads, tokens, head_dim].

Three entry points:
  forward(ids)                 teacher-forced pass over [B, T]; returns logits and the exact cache.
  forward(ids, kv_quant=fn)    same, but every layer's attention reads fn(K, V) at all positions,
                               the current one included: a cache that is kept quantized while decoding
                               (what the FPGA does). Only meaningful for per-token quantizers.
  decode(tok, pos, K, V)       one decode step that reads a given cache of positions < pos
                               ("compress once"): the current position's own k, v are exact.

Self-test:  python -I tinyllama.py <stories260K.bin> <tok512.bin> [golden_dir] [valid.txt]
"""
import math, os, struct, sys
import numpy as np
import torch


# ----------------------------------------------------------------------------- tokenizer (run.c encode/decode)
class Tokenizer:
    """tokenizer.bin as written by llama2.c's tokenizer.py export; encode() ports run.c's encode()."""

    def __init__(self, path, vocab_size):
        raw = open(path, "rb").read()
        self.max_token_length = struct.unpack_from("<i", raw, 0)[0]
        off = 4
        self.vocab, self.scores = [], []
        for _ in range(vocab_size):
            score, ln = struct.unpack_from("<fi", raw, off)
            off += 8
            self.vocab.append(raw[off:off + ln])
            self.scores.append(score)
            off += ln
        assert off == len(raw), "tokenizer file has trailing bytes: wrong vocab size?"
        self.lookup = {}
        for i, v in enumerate(self.vocab):
            self.lookup.setdefault(v, i)
        self.space = self.lookup[b" "]
        # pieces with a space after their first byte would let merges cross the chunk boundaries used by encode()
        self.interior_space = [v for v in self.vocab if b" " in v[1:]]
        self._memo = {}

    def _merge(self, toks):
        """run.c's merge loop: repeatedly merge the adjacent pair whose merged piece has the best score."""
        vocab, scores, lookup = self.vocab, self.scores, self.lookup
        toks = list(toks)
        while True:
            best, best_id, best_idx = -1e10, -1, -1
            for i in range(len(toks) - 1):
                j = lookup.get(vocab[toks[i]] + vocab[toks[i + 1]])
                if j is not None and scores[j] > best:
                    best, best_id, best_idx = scores[j], j, i
            if best_idx < 0:
                return toks
            toks[best_idx:best_idx + 2] = [best_id]

    def _chars(self, data):
        """One token per UTF-8 code point, byte fallback (+3) for code points not in the vocabulary."""
        out = []
        for ch in data.decode("utf-8", errors="surrogateescape"):
            b = ch.encode("utf-8", errors="surrogateescape")
            j = self.lookup.get(b)
            out.extend([j] if j is not None else [x + 3 for x in b])
        return out

    def encode_direct(self, text, bos=True):
        """Exactly run.c: optional BOS, dummy-prefix space, characters, then global merging."""
        data = text.encode("utf-8")
        toks = ([self.space] if data else []) + self._chars(data)
        return ([1] if bos else []) + self._merge(toks)

    def encode(self, text, bos=True):
        """Same result as encode_direct when no piece has an interior space: merges cannot cross a space
        that starts a chunk, so each ' word' chunk is merged once and memoised."""
        if self.interior_space:
            return self.encode_direct(text, bos)
        data = text.encode("utf-8")
        out = [1] if bos else []
        if not data:
            return out
        memo = self._memo
        for chunk in (b" " + data).split(b" ")[1:]:
            t = memo.get(chunk)
            if t is None:
                t = memo[chunk] = self._merge([self.space] + self._chars(chunk))
            out.extend(t)
        return out

    def piece(self, i):
        v = self.vocab[i]
        if len(v) == 6 and v.startswith(b"<0x") and v.endswith(b">"):
            return bytes([int(v[3:5], 16)])
        return v

    def decode(self, ids):
        return b"".join(self.piece(int(i)) for i in ids if int(i) > 2).decode("utf-8", errors="replace")


# ----------------------------------------------------------------------------- model
class TinyLlama:
    def __init__(self, path, dtype=torch.float32):
        raw = open(path, "rb").read()
        dim, hid, nl, nh, nkv, vocab, seq = struct.unpack("<7i", raw[:28])
        shared = vocab > 0
        vocab = abs(vocab)
        hs = dim // nh
        kvd = nkv * hs
        f = np.frombuffer(raw, dtype="<f4", offset=28)
        o = 0

        def take(*shape):
            nonlocal o
            n = int(np.prod(shape))
            a = torch.tensor(f[o:o + n].reshape(shape).copy(), dtype=dtype)
            o += n
            return a

        self.emb = take(vocab, dim)
        self.rms_att = take(nl, dim)
        self.wq = take(nl, dim, dim)
        self.wk = take(nl, kvd, dim)
        self.wv = take(nl, kvd, dim)
        self.wo = take(nl, dim, dim)
        self.rms_ffn = take(nl, dim)
        self.w1 = take(nl, hid, dim)
        self.w2 = take(nl, dim, hid)
        self.w3 = take(nl, hid, dim)
        self.rms_final = take(dim)
        o += seq * hs                                   # two legacy RoPE tables of seq * hs / 2 floats each
        self.wcls = self.emb if shared else take(vocab, dim)
        assert o == len(f), (o, len(f))
        self.dim, self.hidden, self.n_layers, self.n_heads, self.n_kv_heads = dim, hid, nl, nh, nkv
        self.vocab_size, self.seq_len, self.head_dim, self.kv_mul = vocab, seq, hs, nh // nkv
        self.dtype = dtype
        self.freq = 1.0 / (10000.0 ** (torch.arange(0, hs, 2, dtype=torch.float64) / hs))   # [hs/2]
        self.n_params = int(o - seq * hs)

    # -- pieces
    @staticmethod
    def rmsnorm(x, w):
        return x * torch.rsqrt((x * x).mean(-1, keepdim=True) + 1e-5) * w

    def rope(self, x, pos):
        """x [B, heads, T, hs]; pos [T]. Rotates pairs (2i, 2i+1) by pos * freq_i, as run.c."""
        ang = pos.to(torch.float64)[:, None] * self.freq                 # [T, hs/2]
        c, s = ang.cos().to(x.dtype), ang.sin().to(x.dtype)
        x0, x1 = x[..., 0::2], x[..., 1::2]
        return torch.stack([x0 * c - x1 * s, x0 * s + x1 * c], -1).flatten(-2)

    def qkv(self, l, xn, pos):
        """-> rotated q [B, nh, T, hs], unrotated k, rotated k, v  (all [B, nkv, T, hs])."""
        B, T, _ = xn.shape
        q = (xn @ self.wq[l].T).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = (xn @ self.wk[l].T).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = (xn @ self.wv[l].T).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        return self.rope(q, pos), k, self.rope(k, pos), v

    def attend(self, q, K, V, mask=None):
        """-> concatenated head outputs [B, Tq, dim] (the input of wo)."""
        Kx = K.repeat_interleave(self.kv_mul, dim=1)
        Vx = V.repeat_interleave(self.kv_mul, dim=1)
        s = q @ Kx.transpose(-1, -2) / math.sqrt(self.head_dim)
        if mask is not None:
            s = s.masked_fill(mask, float("-inf"))
        o = torch.softmax(s, -1) @ Vx
        return o.transpose(1, 2).reshape(q.shape[0], q.shape[2], self.dim)

    def _ffn(self, l, x):
        xn = self.rmsnorm(x, self.rms_ffn[l])
        return x + (torch.nn.functional.silu(xn @ self.w1[l].T) * (xn @ self.w3[l].T)) @ self.w2[l].T

    # -- entry points
    @torch.no_grad()
    def forward(self, ids, kv_quant=None, want=("K", "V")):
        """ids [B, T] -> (logits [B, T, vocab], dict of per-layer lists for the names in `want`:
        K (rotated keys), V, Kpre (keys before RoPE), attn (attention output before wo))."""
        B, T = ids.shape
        x = self.emb[ids]
        pos = torch.arange(T)
        mask = torch.triu(torch.ones(T, T, dtype=torch.bool), 1)
        out = {n: [] for n in want}
        for l in range(self.n_layers):
            q, kpre, k, v = self.qkv(l, self.rmsnorm(x, self.rms_att[l]), pos)
            kr, vr = (k, v) if kv_quant is None else kv_quant(k, v)
            a = self.attend(q, kr, vr, mask)
            x = self._ffn(l, x + a @ self.wo[l].T)
            for n, t in (("K", k), ("V", v), ("Kpre", kpre), ("attn", a)):
                if n in out:
                    out[n].append(t)
        return self.rmsnorm(x, self.rms_final) @ self.wcls.T, out

    @torch.no_grad()
    def decode(self, tok, pos, K, V, want_attn=False):
        """tok [B]; K, V: lists of [B, nkv, pos, hs] holding positions < pos -> logits [B, vocab]."""
        x = self.emb[tok][:, None, :]
        p = torch.tensor([pos])
        attn = []
        for l in range(self.n_layers):
            q, _, k, v = self.qkv(l, self.rmsnorm(x, self.rms_att[l]), p)
            a = self.attend(q, torch.cat([K[l], k], 2), torch.cat([V[l], v], 2))
            x = self._ffn(l, x + a @ self.wo[l].T)
            if want_attn:
                attn.append(a[:, 0])
        logits = (self.rmsnorm(x, self.rms_final) @ self.wcls.T)[:, 0]
        return (logits, attn) if want_attn else logits

    @torch.no_grad()
    def generate(self, prompt, steps):
        """Greedy, like `run -t 0`: returns the argmax at every position (prompt positions included)."""
        ids = list(prompt)
        out = []
        for pos in range(steps):
            logits, _ = self.forward(torch.tensor([ids[:pos + 1]]), want=())
            a = int(logits[0, -1].argmax())
            out.append(a)
            if pos + 1 >= len(ids):
                if a == 1:
                    break
                ids.append(a)
        return out


# ----------------------------------------------------------------------------- corpus helpers
def load_stories(path, max_bytes=None):
    """TinyStories text file -> list of stories (the first, possibly partial, record is dropped)."""
    with open(path, "rb") as f:
        data = f.read() if max_bytes is None else f.read(max_bytes)
    parts = data.decode("utf-8", errors="replace").split("<|endoftext|>")
    return [p.strip() for p in parts[1:-1] if p.strip()]


def token_stream(tok, stories):
    """Concatenated stream as in llama2.c training: BOS + encode(story) for each story.
    Returns (int16 array, array of story start offsets)."""
    ids, starts = [], []
    for s in stories:
        starts.append(len(ids))
        ids.extend(tok.encode(s, bos=True))
    return np.asarray(ids, dtype=np.int16), np.asarray(starts)


def windows(stream, starts, length, n, seed=0):
    """n non-overlapping windows of `length` tokens, each starting at a story start (position 0 is BOS)."""
    cand, nxt = [], 0
    for s in starts:
        if s >= nxt and s + length <= len(stream):
            cand.append(int(s))
            nxt = s + length
    cand = np.asarray(cand)
    if n < len(cand):
        cand = np.sort(np.random.default_rng(seed).choice(cand, size=n, replace=False))
    return torch.tensor(np.stack([stream[c:c + length] for c in cand]).astype(np.int64)), len(cand)


# ----------------------------------------------------------------------------- self-test
if __name__ == "__main__":
    ckpt, tokp = sys.argv[1], sys.argv[2]
    golden = sys.argv[3] if len(sys.argv) > 3 else None
    valid = sys.argv[4] if len(sys.argv) > 4 else None
    m = TinyLlama(ckpt)
    tok = Tokenizer(tokp, m.vocab_size)
    print(f"model: dim {m.dim}, hidden {m.hidden}, layers {m.n_layers}, heads {m.n_heads}, kv heads {m.n_kv_heads}, "
          f"vocab {m.vocab_size}, seq_len {m.seq_len}, params {m.n_params}")
    print(f"tokenizer: {len(tok.vocab)} pieces, pieces with an interior space: {tok.interior_space}, "
          f"duplicate strings: {len(tok.vocab) - len(tok.lookup)}")

    p = tok.encode("Once upon a time")
    g = m.generate(p, 120)
    print("prompt tokens:", p)
    print("greedy fp32 continuation:", repr(tok.decode(p + g[len(p) - 1:])))

    # cached decode == uncached forward
    ids = torch.tensor([p + g[len(p) - 1:60]])
    logits, c = m.forward(ids)
    worst = 0.0
    for pos in (1, 7, 30, ids.shape[1] - 1):
        lg = m.decode(ids[:, pos], pos, [k[:, :, :pos] for k in c["K"]], [v[:, :, :pos] for v in c["V"]])
        worst = max(worst, float((lg - logits[:, pos]).abs().max()))
    print(f"max |decode - forward| logit difference: {worst:.2e}")

    if golden:
        import glob
        agree = total = 0
        for fpath in sorted(glob.glob(os.path.join(golden, "*.tokens"))):
            v = np.frombuffer(open(fpath, "rb").read(), dtype="<i4")
            npr, nout = int(v[0]), int(v[1])
            prompt, fp4 = v[2:2 + npr].tolist(), v[2 + npr:2 + npr + nout].tolist()
            txt = open(fpath.replace(".tokens", ".prompt.txt"), encoding="utf-8").read()
            mine = tok.encode_direct(txt)
            fed = prompt + fp4[npr - 1:nout - 1]                    # what the FP4 kernel was fed at each position
            lg, _ = m.forward(torch.tensor([fed]), want=())
            am = lg[0].argmax(-1).tolist()
            a = sum(int(am[i] == fp4[i]) for i in range(npr - 1, nout))
            agree += a; total += nout - (npr - 1)
            print(f"  {os.path.basename(fpath):14s} tokenizer port == run.c prompt tokens: {mine == prompt}   "
                  f"fp32 argmax == FP4 golden token at {a}/{nout - (npr - 1)} generated positions")
        print(f"teacher-forced on the FP4 golden trajectories: fp32 argmax agrees at {agree}/{total} = {100*agree/total:.1f}%")

    if valid:
        stories = load_stories(valid, max_bytes=3_000_000)
        same = all(tok.encode(s) == tok.encode_direct(s) for s in stories[:150])
        stream, starts = token_stream(tok, stories)
        w, navail = windows(stream, starts, 257, 256)
        lg, _ = m.forward(w[:, :-1], want=())
        nll = torch.nn.functional.cross_entropy(lg.reshape(-1, m.vocab_size).double(), w[:, 1:].reshape(-1))
        print(f"chunked encode == direct encode on 150 stories: {same}")
        print(f"{len(stories)} stories, {len(stream)} tokens ({len(stream)/len(stories):.0f} per story, "
              f"{sum(len(s.encode()) for s in stories)/len(stream):.2f} bytes per token); "
              f"mean cross-entropy on {w.shape[0]} windows of 256: {float(nll):.4f} nats = {float(nll)/math.log(2):.4f} bits")
