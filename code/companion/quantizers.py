"""
KV-cache quantizer formats with stored-bits accounting.

A config string selects format, group size and layout:

    int:<bits>:<group>[:<layout>]     asymmetric uniform (min/max), fp16 scale + fp16 zero per group
                                      (what KIVI / most INT-k KV methods store)
    intsym:<bits>:<group>[:<layout>]  symmetric uniform (absmax), fp16 scale per group
    pow2:<bits>:<group>[:<layout>]    symmetric integer with a power-of-two scale, one 8-bit exponent per group.
                                      pow2:8:8:per_token is the FPGA accelerator's cache format: smallest e with
                                      max|x| <= 127 * 2^e, round half away from zero, clamp to +-127
    e2m1:<group>[:<layout>]           FP4 E2M1 values, one E4M3 scale per group (DeepSeek-V4.1 main KV uses group 16;
                                      NVFP4 is the same plus a global fp32 scale we ignore)
    mxfp4[:<layout>]                  FP4 E2M1 values, one UE8M0 (power-of-two) scale per 32 (OCP MX spec)
    fp8[:<layout>]                    E4M3 per element, one fp16 scale per 128 (reference)
    fp16                              IEEE half precision per element
    none                              exact cache

layout (where groups run):
    kivi        keys grouped along tokens (per channel), values along head_dim (per token)   [default]
    per_token   both along head_dim
    per_channel both along tokens

Stored bits per element = payload bits + metadata bits * (number of groups) / (number of elements).
Tensors are [batch, heads, tokens, head_dim]; dim 2 = tokens, dim 3 = head_dim.
A last group that is not full is quantized on its own elements (2026-11-30: it used to be zero-padded,
which widened the min/max range and under-counted metadata; only configs whose group exceeded the axis
length were affected).
"""
import math
import torch

E2M1_LEVELS = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])


def _group(x, group_dim, g):
    xt = x.movedim(group_dim, -1)
    shp = xt.shape
    n = shp[-1]
    pad = (-n) % g
    if pad:   # repeat the last element: leaves min, max and absmax of the last group unchanged
        xt = torch.cat([xt, xt[..., -1:].expand(*shp[:-1], pad)], -1)
    return xt.reshape(*shp[:-1], -1, g), shp, n


def _ungroup(gq, shp, n, group_dim):
    return gq.reshape(*shp[:-1], -1)[..., :n].movedim(-1, group_dim)


def _to_fp16(t):
    return t.to(torch.float16).to(t.dtype)


def _to_e4m3(t):
    # emulate E4M3 (max 448); clamp then round-trip through the float8 dtype
    t = t.clamp(-448, 448)
    return t.to(torch.float8_e4m3fn).to(t.dtype)


def _to_ue8m0(t):
    # unsigned power-of-two scale: 2^ceil(log2 t)
    return torch.exp2(torch.ceil(torch.log2(t.clamp_min(1e-30))))


# Each quantizer returns (dequantized tensor, integer codes or None, number of code values).

def q_int_asym(x, bits, g, group_dim):
    levels = 2 ** bits - 1
    gq, shp, n = _group(x, group_dim, g)
    mn = _to_fp16(gq.amin(-1, keepdim=True))
    mx = gq.amax(-1, keepdim=True)
    scale = _to_fp16((mx - mn).clamp_min(1e-8) / levels)
    q = torch.round((gq - mn) / scale).clamp_(0, levels)
    return _ungroup(q * scale + mn, shp, n, group_dim), _ungroup(q, shp, n, group_dim), levels + 1


def q_int_sym(x, bits, g, group_dim):
    qmax = 2 ** (bits - 1) - 1
    gq, shp, n = _group(x, group_dim, g)
    scale = _to_fp16(gq.abs().amax(-1, keepdim=True).clamp_min(1e-8) / qmax)
    q = torch.round(gq / scale).clamp_(-qmax - 1, qmax)
    return _ungroup(q * scale, shp, n, group_dim), _ungroup(q + qmax + 1, shp, n, group_dim), 2 * qmax + 2


def q_pow2(x, bits, g, group_dim):
    qmax = 2 ** (bits - 1) - 1
    gq, shp, n = _group(x, group_dim, g)
    amax = gq.abs().amax(-1, keepdim=True).double()
    m, k = torch.frexp(amax / qmax)                      # amax / qmax = m * 2^k, m in [0.5, 1)
    e = k - (m == 0.5).to(k.dtype)                       # smallest e with amax <= qmax * 2^e
    scale = torch.exp2(e.to(x.dtype))
    y = gq / scale
    q = (torch.sign(y) * torch.floor(y.abs() + 0.5)).clamp_(-qmax, qmax)   # round half away from zero
    q = torch.where(amax > 0, q, torch.zeros_like(q))
    return _ungroup(q * scale, shp, n, group_dim), _ungroup(q + qmax, shp, n, group_dim), 2 * qmax + 1


def _q_e2m1_values(y):
    """Round |y| (already scaled so max ~ 6) to nearest E2M1 level, keep sign. -> (values, codes 0..15)."""
    lv = E2M1_LEVELS.to(y.device, y.dtype)
    a = y.abs().clamp(max=6.0)
    # nearest level (ties to the larger level, matching round-half-away for simplicity)
    idx = torch.bucketize(a, ((lv[:-1] + lv[1:]) / 2).contiguous())
    neg = (y < 0) & (idx > 0)
    return torch.where(neg, -lv[idx], lv[idx]), (idx + 8 * neg).to(y.dtype)


def q_e2m1(x, g, group_dim, scale_fmt="e4m3"):
    gq, shp, n = _group(x, group_dim, g)
    amax = gq.abs().amax(-1, keepdim=True).clamp_min(1e-8)
    s = amax / 6.0
    s = _to_e4m3(s) if scale_fmt == "e4m3" else _to_ue8m0(s)
    s = s.clamp_min(1e-8)
    val, code = _q_e2m1_values((gq / s).contiguous())
    return _ungroup(val * s, shp, n, group_dim), _ungroup(code, shp, n, group_dim), 16


def q_fp8(x, g, group_dim):
    gq, shp, n = _group(x, group_dim, g)
    s = _to_fp16(gq.abs().amax(-1, keepdim=True).clamp_min(1e-8) / 448.0)
    return _ungroup(_to_e4m3(gq / s) * s, shp, n, group_dim), None, 0


LAYOUTS = {"kivi": (2, 3), "per_token": (3, 3), "per_channel": (2, 2)}


def parse(cfg):
    """-> dict with kind, layout, group, payload bits, metadata bits per group, and the nominal
    stored bits per element `bits` (payload + metadata / group, i.e. for full groups)."""
    p = cfg.split(":")
    kind = p[0]
    d = dict(kind=kind, layout="kivi", group=1, bits_payload=16.0, meta=0)
    if kind in ("none", "fp16"):
        pass
    elif kind in ("int", "intsym", "pow2"):
        d.update(bits_payload=int(p[1]), group=int(p[2]), meta={"int": 32, "intsym": 16, "pow2": 8}[kind])
        if len(p) > 3: d["layout"] = p[3]
    elif kind == "e2m1":
        d.update(bits_payload=4, group=int(p[1]), meta=8)
        if len(p) > 2: d["layout"] = p[2]
    elif kind == "mxfp4":
        d.update(bits_payload=4, group=32, meta=8)
        if len(p) > 1: d["layout"] = p[1]
    elif kind == "fp8":
        d.update(bits_payload=8, group=128, meta=16)
        if len(p) > 1: d["layout"] = p[1]
    else:
        raise ValueError(cfg)
    d["bits"] = d["bits_payload"] + d["meta"] / d["group"]
    return d


def _one(d, x, group_dim):
    kind = d["kind"]
    if kind == "none":
        return x, None, 0
    if kind == "fp16":
        return _to_fp16(x), None, 0
    if kind == "int":
        return q_int_asym(x, d["bits_payload"], d["group"], group_dim)
    if kind == "intsym":
        return q_int_sym(x, d["bits_payload"], d["group"], group_dim)
    if kind == "pow2":
        return q_pow2(x, d["bits_payload"], d["group"], group_dim)
    if kind == "e2m1":
        return q_e2m1(x, d["group"], group_dim, "e4m3")
    if kind == "mxfp4":
        return q_e2m1(x, 32, group_dim, "ue8m0")
    if kind == "fp8":
        return q_fp8(x, 128, group_dim)
    raise ValueError(kind)


def make(cfg, part="both", flatten_heads=False):
    """Return (fn(k, v) -> (kq, vq), nominal stored bits per element, parsed).
    part: "both", "k" (values left exact) or "v" (keys left exact).
    flatten_heads: treat the heads of one token as a single row [B, 1, T, heads * head_dim] (for models whose
    head_dim is smaller than the group size; groups then run across heads)."""
    d = parse(cfg)
    kdim, vdim = LAYOUTS[d["layout"]]

    def run(x, dim):
        if not flatten_heads:
            return _one(d, x, dim)[0]
        B, H, T, D = x.shape
        y = _one(d, x.transpose(1, 2).reshape(B, 1, T, H * D), dim)[0]
        return y.view(B, T, H, D).transpose(1, 2)

    def fn(k, v):
        return (run(k, kdim) if part in ("both", "k") else k), (run(v, vdim) if part in ("both", "v") else v)

    return fn, d["bits"], d


def with_codes(cfg, x, which, flatten_heads=False):
    """Quantize one tensor (which = "k" or "v") and also return its integer codes and the code alphabet size."""
    d = parse(cfg)
    dim = LAYOUTS[d["layout"]][0 if which == "k" else 1]
    if not flatten_heads:
        return _one(d, x, dim)
    B, H, T, D = x.shape
    y, c, n = _one(d, x.transpose(1, 2).reshape(B, 1, T, H * D), dim)
    back = lambda t: None if t is None else t.view(B, T, H, D).transpose(1, 2)
    return back(y), back(c), n


def stored_bits(cfg, shape, which, flatten_heads=False):
    """Stored bits per element for a tensor of this shape: payload + metadata * groups / elements."""
    d = parse(cfg)
    if d["meta"] == 0:
        return float(d["bits_payload"])
    dim = LAYOUTS[d["layout"]][0 if which == "k" else 1]
    B, H, T, D = shape
    n = T if dim == 2 else (H * D if flatten_heads else D)
    return d["bits_payload"] + d["meta"] * math.ceil(n / d["group"]) / n


def bytes_per_token(cfg, n_layers, n_kv_heads, head_dim):
    return 2 * n_layers * n_kv_heads * head_dim * parse(cfg)["bits"] / 8


if __name__ == "__main__":
    torch.manual_seed(0)
    x = torch.randn(1, 3, 64, 64)
    for c in ["int:4:32", "int:4:16", "int:4:128", "intsym:4:32", "pow2:8:8:per_token", "pow2:4:8:per_token",
              "e2m1:16", "mxfp4", "fp8", "fp16", "int:2:32", "int:1:32"]:
        fn, b, _ = make(c)
        kq, vq = fn(x, x)
        _, codes, n = with_codes(c, x, "v")
        print(f"{c:20s} nominal bits {b:5.2f}  stored K {stored_bits(c, x.shape, 'k'):5.2f} V {stored_bits(c, x.shape, 'v'):5.2f}"
              f"  relMSE K {((kq-x)**2).mean()/(x**2).mean():.5f} V {((vq-x)**2).mean()/(x**2).mean():.5f}"
              f"  code values {n}" + ("" if codes is None else f" (used {int(codes.unique().numel())})"))
    # FPGA rule check: exponent and rounding on hand-picked values
    t = torch.tensor([[[[127.0, -63.4, 0.5, -0.5, 1.5, 2.5, 0.0, 126.6]]]])
    d, c, n = q_pow2(t, 8, 8, 3)
    print("pow2:8 on", t.flatten().tolist(), "->", d.flatten().tolist())
    t2 = t * 1.01
    d2, _, _ = q_pow2(t2, 8, 8, 3)
    print("pow2:8 on 1.01x ->", d2.flatten().tolist(), "(scale doubles once max exceeds 127)")
