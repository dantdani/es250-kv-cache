"""Cache quantizers with explicit storage accounting.

Every quantizer is a deterministic map x -> x_hat applied to a tensor [..., KVH, hs] holding the
keys or the values of one layer (one row per token). Groups are formed inside one token's row,
so the code of a token never depends on other tokens.  rate = payload bits + metadata bits per
element; that is the fixed-width storage a hardware cache needs, not an entropy.

Spec strings (g = group size in elements, 8 = one kv head, 32 = one row of stories260K):
  none                 exact
  fp16                 IEEE half precision
  pow2:B:gG            signed B-bit integers, power-of-two scale per group (8-bit exponent).
                       pow2:8:g8 is the FPGA cache format: smallest e with max|x| <= qmax*2^e,
                       round half away from zero, clamp to +-qmax, qmax = 2^(B-1)-1.
  absmax:B:gG          signed B-bit integers, scale max|x|/qmax stored as fp16 per group
  minmax:B:gG          unsigned B-bit integers, offset and scale stored as fp16 per group (KIVI)
  e2m1:gG:pow2|s16     FP4 E2M1 values +-{0,.5,1,1.5,2,3,4,6}*s, s = power of two (8-bit exponent)
                       or fp16 per group
  lloyd:B              per-channel Lloyd-Max codebook (needs calibration data; no per-token metadata)
  ecsq:STEP            per-channel uniform quantizer, step = STEP * channel std, unbounded index;
                       its rate is the index entropy, estimated separately
"""
import numpy as np
import torch

E2M1_POS = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])


def _group(x, g):
    sh = x.shape
    n = sh[-1] * sh[-2]
    assert n % g == 0, (sh, g)
    return x.reshape(*sh[:-2], n // g, g), sh


def _rha(x):
    """round half away from zero"""
    return torch.sign(x) * torch.floor(x.abs() + 0.5)


def _pow2_exp(amax, qmax):
    """smallest integer e with amax <= qmax * 2^e (elementwise); 0 where amax == 0"""
    safe = amax.clamp_min(torch.finfo(amax.dtype).tiny)
    e = torch.ceil(torch.log2(safe / qmax))
    e = torch.where(qmax * torch.pow(2.0, e - 1) >= amax, e - 1, e)   # repair log2 rounding
    e = torch.where(qmax * torch.pow(2.0, e) < amax, e + 1, e)
    return torch.where(amax > 0, e, torch.zeros_like(e))


def q_pow2(x, B, g):
    xg, sh = _group(x, g)
    qmax = float(2 ** (B - 1) - 1)
    amax = xg.abs().amax(-1, keepdim=True)
    scale = torch.pow(2.0, _pow2_exp(amax, qmax))
    q = _rha(xg / scale).clamp(-qmax, qmax)
    return (q * scale).reshape(sh)


def pow2_codes(x, B, g):
    """integer codes and exponents of the pow2 format (for entropy and collision counts)"""
    xg, sh = _group(x, g)
    qmax = float(2 ** (B - 1) - 1)
    amax = xg.abs().amax(-1, keepdim=True)
    e = _pow2_exp(amax, qmax)
    q = _rha(xg / torch.pow(2.0, e)).clamp(-qmax, qmax)
    return q.reshape(sh).to(torch.int32), e.squeeze(-1).to(torch.int32)


def _fp16(x):
    return x.to(torch.float16).to(x.dtype)


def q_absmax(x, B, g):
    xg, sh = _group(x, g)
    qmax = float(2 ** (B - 1) - 1)
    scale = _fp16(xg.abs().amax(-1, keepdim=True) / qmax)
    scale = torch.where(scale > 0, scale, torch.ones_like(scale))
    q = torch.round(xg / scale).clamp(-qmax, qmax)
    return (q * scale).reshape(sh)


def q_minmax(x, B, g):
    xg, sh = _group(x, g)
    n = float(2 ** B - 1)
    lo = _fp16(xg.amin(-1, keepdim=True))
    hi = xg.amax(-1, keepdim=True)
    scale = _fp16((hi - lo) / n)
    scale = torch.where(scale > 0, scale, torch.ones_like(scale))
    q = torch.round((xg - lo) / scale).clamp(0, n)
    return (q * scale + lo).reshape(sh)


def q_e2m1(x, g, scale_kind):
    xg, sh = _group(x, g)
    amax = xg.abs().amax(-1, keepdim=True)
    if scale_kind == "pow2":
        s = torch.pow(2.0, _pow2_exp(amax, 6.0))
    else:
        s = _fp16(amax / 6.0)
        s = torch.where(s > 0, s, torch.ones_like(s))
    lev = E2M1_POS.to(device=x.device, dtype=x.dtype)
    a = (xg.abs() / s).clamp(max=6.0)
    idx = (a.unsqueeze(-1) - lev).abs().argmin(-1)
    return (torch.sign(xg) * lev[idx] * s).reshape(sh)


class ChannelCodebook:
    """Per-channel scalar quantizers fitted on calibration data. data: [L, N, KVH, hs]."""

    def __init__(self, data, kind, param, iters=60):
        L, N, KVH, hs = data.shape
        self.kind = kind
        d = data.permute(0, 2, 3, 1).reshape(L, KVH, hs, N).double()
        self.mean = d.mean(-1)
        self.std = d.std(-1)
        if kind == "lloyd":
            M = 2 ** int(param)
            qs = (torch.arange(M, dtype=torch.float64) + 0.5) / M
            cb = torch.quantile(d, qs, dim=-1).permute(1, 2, 3, 0).contiguous()   # [L,KVH,hs,M] sorted
            for _ in range(iters):
                edges = 0.5 * (cb[..., 1:] + cb[..., :-1])
                idx = torch.searchsorted(edges, d)
                s = torch.zeros_like(cb).scatter_add_(-1, idx, d)
                c = torch.zeros_like(cb).scatter_add_(-1, idx, torch.ones_like(d))
                cb = torch.where(c > 0, s / c.clamp_min(1), cb)
                cb, _ = torch.sort(cb, -1)
            self.cb = cb
            self.rate = float(param)
        elif kind == "ecsq":
            self.step = float(param) * self.std
            self.rate = float("nan")       # index entropy, measured elsewhere
        else:
            raise ValueError(kind)

    def __call__(self, x, l):
        """x: [B,T,KVH,hs] of layer l"""
        if self.kind == "lloyd":
            cb = self.cb[l].to(x.dtype)                         # [KVH,hs,M]
            edges = 0.5 * (cb[..., 1:] + cb[..., :-1])
            xp = x.permute(2, 3, 0, 1).reshape(x.shape[2], x.shape[3], -1).contiguous()
            idx = torch.searchsorted(edges, xp)
            out = torch.gather(cb, -1, idx)
            return out.reshape(x.shape[2], x.shape[3], x.shape[0], x.shape[1]).permute(2, 3, 0, 1)
        step = self.step[l].to(x.dtype)
        mu = self.mean[l].to(x.dtype)
        return torch.round((x - mu) / step) * step + mu

    def indices(self, x, l):
        step = self.step[l].to(x.dtype)
        mu = self.mean[l].to(x.dtype)
        return torch.round((x - mu) / step).to(torch.int64)


def make(spec, calib=None):
    """-> (fn(x, layer) -> x_hat or None for exact, stored bits per element, payload bits).
    calib: [L, N, KVH, hs] calibration entries of the same component, for lloyd / ecsq."""
    p = spec.split(":")
    kind = p[0]
    if kind == "none":
        return None, 32.0, 32.0
    if kind == "fp16":
        return (lambda x, l: _fp16(x)), 16.0, 16.0
    if kind in ("pow2", "absmax", "minmax"):
        B, g = int(p[1]), int(p[2][1:])
        meta = {"pow2": 8, "absmax": 16, "minmax": 32}[kind]
        f = {"pow2": q_pow2, "absmax": q_absmax, "minmax": q_minmax}[kind]
        return (lambda x, l: f(x, B, g)), B + meta / g, float(B)
    if kind == "e2m1":
        g, sk = int(p[1][1:]), p[2]
        return (lambda x, l: q_e2m1(x, g, sk)), 4 + (8 if sk == "pow2" else 16) / g, 4.0
    if kind in ("lloyd", "ecsq"):
        assert calib is not None, "lloyd / ecsq need calibration data"
        cb = ChannelCodebook(calib, kind, float(p[1]))
        return cb, cb.rate, cb.rate
    raise ValueError(spec)


def entropy_bits(counts):
    c = np.asarray(counts, dtype=np.float64)
    c = c[c > 0]
    pr = c / c.sum()
    return float(-(pr * np.log2(pr)).sum())
