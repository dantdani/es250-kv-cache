"""llama2.c (run.c) forward pass for the TinyStories checkpoints, in PyTorch, with an explicit
key-value cache that can be compressed before it is read.

Two streams are computed for a batch of token sequences under teacher forcing:

  clean : the reference model. Its cache X = (K, V) is exact.
  test  : the same weights, but attention reads a compressed cache.

Compression modes (what the test stream reads at decode position t for cached positions j < t):

  'oneshot'    : Q(K_clean[j]), Q(V_clean[j]). The prefix was computed exactly, its cache was
                 compressed once, and one decode step reads it.
  'maintained' : Q(K_test[j]), Q(V_test[j]). The cache is kept compressed during decoding, so
                 entries written at upper layers were themselves computed from compressed reads.

The entry of the current position (j = t) is read exactly unless quantize_current=True (the FPGA
writes the current row to the cache before attention reads it, so there it is quantized too).

Because the computation at position t depends only on positions <= t, one batched causal pass
gives the decode step at every position t at once, for identical token histories.
"""
import struct

import numpy as np
import torch


class TinyLlama:
    def __init__(self, path, dtype=torch.float32):
        raw = open(path, "rb").read()
        dim, hidden, L, H, KVH, vocab, seq = struct.unpack("<7i", raw[:28])
        assert vocab > 0, "expects shared classifier weights"
        self.dim, self.hidden, self.L, self.H, self.KVH, self.vocab, self.seq = dim, hidden, L, H, KVH, vocab, seq
        self.hs = dim // H
        self.kvd = dim * KVH // H
        self.dtype = dtype
        f = np.frombuffer(raw, dtype="<f4", offset=28)
        o = 0

        def take(*shape):
            nonlocal o
            n = int(np.prod(shape))
            a = torch.tensor(f[o:o + n].reshape(shape).copy(), dtype=dtype)
            o += n
            return a

        self.emb = take(vocab, dim)
        self.rms_att = take(L, dim)
        self.wq = take(L, dim, dim)
        self.wk = take(L, self.kvd, dim)
        self.wv = take(L, self.kvd, dim)
        self.wo = take(L, dim, dim)
        self.rms_ffn = take(L, dim)
        self.w1 = take(L, hidden, dim)
        self.w2 = take(L, dim, hidden)
        self.w3 = take(L, hidden, dim)
        self.rms_final = take(dim)
        # RoPE table exactly as run.c computes it (float32 powf / cosf / sinf on pos * freq)
        hd = np.arange(0, self.hs, 2, dtype=np.float32)
        freq = (np.float32(1.0) / np.power(np.float32(10000.0), hd / np.float32(self.hs))).astype(np.float32)
        val = (np.arange(seq, dtype=np.float32)[:, None] * freq[None, :]).astype(np.float32)
        self.cos = torch.tensor(np.cos(val), dtype=dtype)   # [seq, hs/2]
        self.sin = torch.tensor(np.sin(val), dtype=dtype)

    # ------------------------------------------------------------------ pieces
    @staticmethod
    def _rmsnorm(x, w):
        ss = (x * x).mean(-1, keepdim=True) + 1e-5
        return w * (x / torch.sqrt(ss))

    def _rope(self, v, T):
        """v: [B, T, n_heads, hs]; rotate consecutive pairs by the position angle."""
        v0, v1 = v[..., 0::2], v[..., 1::2]
        c = self.cos[:T][None, :, None, :]
        s = self.sin[:T][None, :, None, :]
        out = torch.empty_like(v)
        out[..., 0::2] = v0 * c - v1 * s
        out[..., 1::2] = v0 * s + v1 * c
        return out

    def _qkv(self, x, l):
        B, T, _ = x.shape
        xb = self._rmsnorm(x, self.rms_att[l])
        q = (xb @ self.wq[l].T).view(B, T, self.H, self.hs)
        k_pre = (xb @ self.wk[l].T).view(B, T, self.KVH, self.hs)
        v = (xb @ self.wv[l].T).view(B, T, self.KVH, self.hs)
        return self._rope(q, T), k_pre, self._rope(k_pre, T), v

    def _attend(self, q, k_past, v_past, k_self, v_self):
        """q [B,T,H,hs]; k/v [B,T,KVH,hs]. Position t reads *_past[j] for j<t and *_self[t]."""
        B, T = q.shape[:2]
        rep = self.H // self.KVH
        kp = k_past.repeat_interleave(rep, dim=2).permute(0, 2, 1, 3)   # [B,H,T,hs]
        vp = v_past.repeat_interleave(rep, dim=2).permute(0, 2, 1, 3)
        ks = k_self.repeat_interleave(rep, dim=2).permute(0, 2, 1, 3)
        vs = v_self.repeat_interleave(rep, dim=2).permute(0, 2, 1, 3)
        qh = q.permute(0, 2, 1, 3)                                      # [B,H,T,hs]
        s = qh @ kp.transpose(-1, -2)                                   # [B,H,T,T]
        sd = (qh * ks).sum(-1)                                          # [B,H,T]
        idx = torch.arange(T)
        s[:, :, idx, idx] = sd
        s = s / (self.hs ** 0.5)
        s = s.masked_fill(torch.triu(torch.ones(T, T, dtype=torch.bool), 1), float("-inf"))
        a = torch.softmax(s, dim=-1)
        ad = a[:, :, idx, idx].clone()                                  # [B,H,T]
        a[:, :, idx, idx] = 0
        out = a @ vp + ad.unsqueeze(-1) * vs                            # [B,H,T,hs]
        return out.permute(0, 2, 1, 3).reshape(B, T, self.dim)

    def _ffn(self, x, l):
        xb = self._rmsnorm(x, self.rms_ffn[l])
        h = torch.nn.functional.silu(xb @ self.w1[l].T) * (xb @ self.w3[l].T)
        return x + h @ self.w2[l].T

    def _logits(self, x):
        return self._rmsnorm(x, self.rms_final) @ self.emb.T

    # ------------------------------------------------------------------ passes
    @torch.no_grad()
    def clean_pass(self, tokens):
        """Reference model. Returns dict: logits [B,T,V]; K_pre, K, V: [L,B,T,KVH,hs]; attn [L,B,T,dim]."""
        x = self.emb[tokens]
        Kpre, K, V, A = [], [], [], []
        for l in range(self.L):
            q, k_pre, k, v = self._qkv(x, l)
            a = self._attend(q, k, v, k, v)
            Kpre.append(k_pre); K.append(k); V.append(v); A.append(a)
            x = x + a @ self.wo[l].T
            x = self._ffn(x, l)
        return {"logits": self._logits(x), "K_pre": torch.stack(Kpre), "K": torch.stack(K),
                "V": torch.stack(V), "attn": torch.stack(A)}

    @torch.no_grad()
    def test_pass(self, tokens, clean, qk=None, qv=None, mode="oneshot", quantize_current=True,
                  layers=None, key_domain="post"):
        """Decode with a compressed cache. qk, qv: callables (x[B,T,KVH,hs], layer) -> reconstruction, or
        None for an exact component. layers: iterable of layers that are compressed (default all).
        key_domain: 'post' compresses keys as cached by llama2.c and the FPGA (after RoPE);
        'pre' compresses them before the rotation and rotates the reconstruction at read time.
        Returns dict: logits, and per-layer squared errors of what attention read."""
        layers = set(range(self.L)) if layers is None else set(layers)
        x = self.emb[tokens]
        T = tokens.shape[1]
        errK, errV, errA, sigK, sigV, sigA = [], [], [], [], [], []
        for l in range(self.L):
            q, k_pre, k, v = self._qkv(x, l)
            on = l in layers

            def comp_k(kpre_src, k_src):
                if not on or qk is None:
                    return k_src
                return qk(k_src, l) if key_domain == "post" else self._rope(qk(kpre_src, l), T)

            def comp_v(v_src):
                return qv(v_src, l) if (on and qv is not None) else v_src

            if mode == "oneshot":
                k_past, v_past = comp_k(clean["K_pre"][l], clean["K"][l]), comp_v(clean["V"][l])
            elif mode == "maintained":
                k_past, v_past = comp_k(k_pre, k), comp_v(v)
            else:
                raise ValueError(mode)
            if quantize_current:
                k_self, v_self = comp_k(k_pre, k), comp_v(v)
            else:
                k_self, v_self = k, v
            a = self._attend(q, k_past, v_past, k_self, v_self)
            # squared deviation of the stored entries from the reference cache, per (b, position)
            errK.append(((k_past - clean["K"][l]) ** 2).sum((-1, -2)))
            errV.append(((v_past - clean["V"][l]) ** 2).sum((-1, -2)))
            sigK.append((clean["K"][l] ** 2).sum((-1, -2)))
            sigV.append((clean["V"][l] ** 2).sum((-1, -2)))
            errA.append(((a - clean["attn"][l]) ** 2).sum(-1))
            sigA.append((clean["attn"][l] ** 2).sum(-1))
            x = x + a @ self.wo[l].T
            x = self._ffn(x, l)
        st = torch.stack
        return {"logits": self._logits(x), "errK": st(errK), "errV": st(errV), "errA": st(errA),
                "sigK": st(sigK), "sigV": st(sigV), "sigA": st(sigA)}

    @torch.no_grad()
    def sample(self, n, T, seed=0, temperature=1.0, chunk=64, prompts=None, greedy=False):
        """Ancestral samples from the reference model, starting at BOS (token 1) or at the given
        prompts [n, P]. greedy=True takes the argmax instead (run.c at temperature 0). Generation
        continues through BOS tokens, as in the model's training stream. Returns int64 [n, T]."""
        g = torch.Generator().manual_seed(seed)
        out = []
        for s in range(0, n, chunk):
            b = min(chunk, n - s)
            pr = None if prompts is None else prompts[s:s + b]
            toks = torch.ones(b, 1, dtype=torch.long) if pr is None else pr[:, :1].clone()
            # incremental decoding with an exact cache
            Kc = [torch.empty(b, 0, self.KVH, self.hs, dtype=self.dtype) for _ in range(self.L)]
            Vc = [torch.empty(b, 0, self.KVH, self.hs, dtype=self.dtype) for _ in range(self.L)]
            for t in range(T - 1):
                x = self.emb[toks[:, t:t + 1]]
                for l in range(self.L):
                    xb = self._rmsnorm(x, self.rms_att[l])
                    q = (xb @ self.wq[l].T).view(b, 1, self.H, self.hs)
                    k = (xb @ self.wk[l].T).view(b, 1, self.KVH, self.hs)
                    v = (xb @ self.wv[l].T).view(b, 1, self.KVH, self.hs)
                    c = self.cos[t][None, None, None, :]; sn = self.sin[t][None, None, None, :]

                    def rot(z):
                        o = torch.empty_like(z)
                        o[..., 0::2] = z[..., 0::2] * c - z[..., 1::2] * sn
                        o[..., 1::2] = z[..., 0::2] * sn + z[..., 1::2] * c
                        return o
                    q, k = rot(q), rot(k)
                    Kc[l] = torch.cat([Kc[l], k], 1); Vc[l] = torch.cat([Vc[l], v], 1)
                    rep = self.H // self.KVH
                    kk = Kc[l].repeat_interleave(rep, dim=2).permute(0, 2, 1, 3)
                    vv = Vc[l].repeat_interleave(rep, dim=2).permute(0, 2, 1, 3)
                    sc = (q.permute(0, 2, 1, 3) @ kk.transpose(-1, -2)) / (self.hs ** 0.5)
                    a = (torch.softmax(sc, -1) @ vv).permute(0, 2, 1, 3).reshape(b, 1, self.dim)
                    x = x + a @ self.wo[l].T
                    x = self._ffn(x, l)
                if pr is not None and t + 1 < pr.shape[1]:
                    nxt = pr[:, t + 1:t + 2]
                elif greedy:
                    nxt = self._logits(x)[:, 0].argmax(-1, keepdim=True)
                else:
                    lg = self._logits(x)[:, 0].double() / temperature
                    nxt = torch.multinomial(torch.softmax(lg, -1), 1, generator=g)
                toks = torch.cat([toks, nxt], 1)
            out.append(toks)
        return torch.cat(out, 0)


def dist_metrics(logits_p, logits_q, targets=None):
    """Full-vocabulary comparison of two next-token laws given as logits [..., V].
    Returns dict of tensors [...]: kl (bits, D(p||q)), tv, js (bits), agree (argmax equal),
    Hp, Hq (entropy, bits), and dll (log2 p(target) - log2 q(target), bits) if targets given."""
    lp = torch.log_softmax(logits_p.double(), -1)
    lq = torch.log_softmax(logits_q.double(), -1)
    p, q = lp.exp(), lq.exp()
    ln2 = np.log(2.0)
    kl = (p * (lp - lq)).sum(-1) / ln2
    tv = 0.5 * (p - q).abs().sum(-1)
    m = 0.5 * (p + q)
    lm = torch.log(m.clamp_min(1e-300))
    js = 0.5 * ((p * (lp - lm)).sum(-1) + (q * (lq - lm)).sum(-1)) / ln2
    out = {"kl": kl.clamp_min(0.0), "tv": tv, "js": js.clamp_min(0.0),
           "agree": (logits_p.argmax(-1) == logits_q.argmax(-1)).double(),
           "Hp": -(p * lp).sum(-1) / ln2, "Hq": -(q * lq).sum(-1) / ln2}
    if targets is not None:
        out["dll"] = (lp.gather(-1, targets.unsqueeze(-1)) - lq.gather(-1, targets.unsqueeze(-1))).squeeze(-1) / ln2
        out["nll_p"] = -lp.gather(-1, targets.unsqueeze(-1)).squeeze(-1) / ln2
    return out
