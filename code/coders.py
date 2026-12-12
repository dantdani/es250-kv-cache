"""
Simple coders that exploit memory in the KV cache, against a memoryless and a temporal-block benchmark (11 December 2026).

A channel is one coordinate (layer, kv head, dim) of the keys (after RoPE, as cached) or of the values, seen as a
time series x[s, t] (s = sequence, t = token). Static parameters are fitted on calibration documents; every number
reported is measured on evaluation documents (disjoint document ids). Coders (all built on a uniform integer quantizer):

  base:b<b>    the project's "int:<b>:32" through quantizers.with_codes (keys: min/max per channel per 32 tokens;
               values: per token per 32 dims; 32 bits of metadata per group of 32 numbers)
  mean:b<b>    subtract the calibration mean of the channel (fp16), then base, add it back
  dfit:b<b>    closed-loop predictive coding along tokens, prediction a_c * xhat[t-1], a_c = lag-1 regression slope on
               calibration (fp16); residual quantized with b bits, min/max of the open-loop residual per channel per
               group of 32 tokens (fp16 scale + fp16 zero); token 0 coded with "int:<b>:32:per_token"
  d1:b<b>      the same with a_c = 1 (plain delta coding)
  dct:m<b>     orthonormal DCT-II over aligned blocks of 32 tokens per channel, all 32 coefficients of a channel rounded
               with one step = sqrt(12 * D_cal) where D_cal is the calibration distortion of base:b<b> for that channel
  pca:m<b>     KLT across the head_dim coordinates of each (layer, head) (basis and mean from calibration, fp16), one
               step per (layer, head) = sqrt(12 * mean calibration distortion of base:b<b> over the head)

Rates are bits per cached number = payload + per-group metadata. rate_fixed: b-bit payload. rate_ent: an ideal entropy
coder with a static model fitted on calibration only (code length = cross-entropy of the evaluation symbols):
  base, mean, dfit, d1   histogram of the calibration symbols per channel, add-one smoothing over the 2^b symbols
                         (the first token of the delta coders stays at b bits)
  pca                    histogram per (layer, head, component) over the calibration symbol range, add-one smoothing,
                         one escape symbol followed by 16 raw bits for symbols outside that range
                         (rate_ent_param: the parametric model below, for comparison)
  dct                    per (channel, coefficient) a discretised Gaussian or Laplace density (family, location and scale
                         from the calibration coefficients), mixed with 2^-10 of a uniform law on 16-bit integers.
                         A histogram is not used here: there are only n_cal * T / 32 calibration samples per coefficient.
The transform coders have no fixed-rate variant (rate_fixed = NaN). Static side information (means, slopes, bases, steps)
and the size of the static entropy tables (16 bits per entry) are reported separately, in bits and per cached number when
amortised over one 4,096-token context.

Benchmarks per channel at the measured distortion D_c:
  R_G    = 0.5 log2(var_c / D_c)                    memoryless Gaussian (var_c on evaluation data)
  R_blk  = reverse water-filling on the 32 eigenvalues of the covariance of 32 consecutive (aligned) tokens of the
           channel, estimated on calibration + evaluation about the global channel mean

  python coders.py --synthetic --out ../results/coders/synthetic.json
  python coders.py --model HuggingFaceTB/SmolLM2-135M --dataset wikitext2 --n_cal 64 --n_eval 64 --seq_len 512 \
         --device cuda:0 --out ../results/coders/smol135m_wikitext2.json
"""
import argparse, json, math, os, sys, time, zlib

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
os.environ.setdefault("RAYON_NUM_THREADS", "4")              # the tokenizer's thread pool
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import stream_stats                                    # HF, Tiny; puts companion/ on the path
import quantizers
import text_sources

BLOCK = 32
META = 32                 # bits per group: fp16 scale + fp16 zero
ESC_BITS = 16             # raw bits after an escape symbol
QMAX = 32767              # transform-coder symbols are 16-bit integers
KCAP = 8192               # largest histogram window per context for the transform-coder symbols
EPS_MIX = 2.0 ** -10      # weight of the uniform 16-bit fallback in the parametric model
CTX_TOKENS = 4096         # context length over which static side information is amortised
TIMES = {}


def tick(k, t0):
    TIMES[k] = TIMES.get(k, 0.0) + time.time() - t0
    return time.time()


def fp16(t):
    return t.to(torch.float16).to(t.dtype)


def ch(x4):
    """[N, H, T, d] -> [N, C, T], channel = h * d + j."""
    N, H, T, d = x4.shape
    return x4.permute(0, 1, 3, 2).reshape(N, H * d, T)


def sse(q4, x4):
    """Per-channel sum of squared errors, [C] float64."""
    e = q4 - x4
    return (e * e).sum((0, 2)).double().reshape(-1)


def hist_codes(c4, K):
    """Codes [N, H, T, d] in 0..K-1 -> counts per channel [C, K]."""
    N, H, T, d = c4.shape
    C = H * d
    idx = c4.to(torch.int32) + (torch.arange(C, device=c4.device, dtype=torch.int32) * K).view(1, H, 1, d)
    return torch.bincount(idx.reshape(-1), minlength=C * K).view(C, K).double()


def xent(hc, he):
    """Static model = calibration histogram with add-one smoothing. -> (cross-entropy of the evaluation symbols,
    plug-in entropy of the evaluation symbols), bits per symbol, per context."""
    p = (hc + 1.0) / (hc.sum(1, keepdim=True) + hc.shape[1])
    ne = he.sum(1).clamp_min(1.0)
    ce = -(he * torch.log2(p)).sum(1) / ne
    pe = he / ne[:, None]
    return ce, -(pe * torch.log2(pe.clamp_min(1e-300))).sum(1)


def window_xent(qc, qe):
    """Integer symbols without a fixed alphabet, [contexts, samples]. Static model: histogram of the calibration symbols
    over their range [lo, lo + K) per context (K <= KCAP), add-one smoothing over K symbols + one escape; an escaped
    symbol costs the escape + ESC_BITS. -> (cross-entropy [ctx], plug-in entropy [ctx], table entries)."""
    C = qe.shape[0]
    lo = qc.amin(1, keepdim=True)
    Kc = (qc.amax(1, keepdim=True) - lo + 1).clamp_max(KCAP)
    Kmax = int(Kc.max())
    off = (torch.arange(C, device=qe.device, dtype=torch.int32) * (Kmax + 1))[:, None]

    def table(q):
        i = q - lo
        i.masked_fill_((i < 0) | (i >= Kc), float(Kmax))
        return torch.bincount((i.to(torch.int32) + off).reshape(-1), minlength=C * (Kmax + 1)).view(C, Kmax + 1).double()

    hc, he = table(qc), table(qe)
    Kf = Kc.double()
    p = (hc + 1.0) / (hc.sum(1, keepdim=True) + Kf + 1.0)
    ne = he.sum(1)
    ce = -(he * torch.log2(p)).sum(1) / ne + ESC_BITS * he[:, Kmax] / ne
    pe = he / ne[:, None]
    hin = -(pe * torch.log2(pe.clamp_min(1e-300))).sum(1)
    return ce, hin, float(Kf.sum() + C)


def param_fit(coef):
    """coef [contexts, samples] -> location, scale, family (True = Laplace, False = Gaussian: the family with the
    smaller maximum-likelihood entropy on the calibration coefficients). Scale: Laplace b, or sqrt(2) * sd."""
    loc = coef.mean(1, keepdim=True)
    sg = coef.std(1, keepdim=True).clamp_min(1e-12)
    bl = (coef - loc).abs().mean(1, keepdim=True).clamp_min(1e-12)
    lap = torch.log2(2 * math.e * bl) < 0.5 * torch.log2(2 * math.pi * math.e * sg * sg)
    return loc, torch.where(lap, bl, sg * math.sqrt(2.0)), lap.reshape(-1)


def param_bits(q, delta, model):
    """Mean code length (bits, per context) of integer symbols q [contexts, samples] (value q * delta, delta
    [contexts, 1]) under the static discretised density, mixed with EPS_MIX of a uniform law on 16-bit integers."""
    loc, scale, lap = model
    out = torch.zeros(q.shape[0], dtype=torch.float64, device=q.device)
    for fam, tail in ((lap, lambda z: torch.exp(-z)), (~lap, torch.erfc)):      # tail(|x| / scale) = 2 P(X - loc > |x|)
        rows = fam.nonzero()[:, 0]
        if len(rows) == 0:
            continue
        every = len(rows) == q.shape[0]
        qq, dl, lc, sc = (q, delta, loc, scale) if every else (q[rows], delta[rows], loc[rows], scale[rows])
        lo = (qq - 0.5) * dl - lc
        hi = lo + dl
        straddle = ((lo < 0) & (hi > 0)).to(lo.dtype)
        A, B = tail(lo.abs_() / sc), tail(hi.abs_() / sc)
        p = torch.lerp(0.5 * (A - B).abs_(), 1.0 - 0.5 * (A + B), straddle)
        out[rows] = -torch.log2(p.mul_(1.0 - EPS_MIX).add_(EPS_MIX * 2.0 ** -16)).mean(1).double()
    return out


def dct_matrix(n, dev):
    k = torch.arange(n, dtype=torch.float64)[:, None]
    i = torch.arange(n, dtype=torch.float64)[None, :]
    M = torch.cos(math.pi * (i + 0.5) * k / n) * math.sqrt(2.0 / n)
    M[0] /= math.sqrt(2.0)
    return M.float().to(dev)                              # rows = frequencies, M @ M.T = I


def delta_pass(x4, which, flatten, a2, bits):
    """Closed-loop predictive coder for all bit widths and both predictors at once.
    a2 [V, C]. -> squared-error sums [nb, V, C], symbol counts of tokens >= 1 [nb, V, C, 2^max b], bits of the first token."""
    N, H, T, d = x4.shape
    C, dev, nb, V = H * d, x4.device, len(bits), a2.shape[0]
    x = ch(x4)
    lev = torch.tensor([2.0 ** b - 1 for b in bits], device=dev).view(nb, 1, 1, 1)
    r = x[None, :, :, 1:] - a2[:, None, :, None] * x[None, :, :, :-1]                 # open-loop residual, tokens 1..T-1
    r = torch.cat([r[..., :1], r, r[..., -1:].expand(V, N, C, (-T) % BLOCK)], -1).reshape(V, N, C, -1, BLOCK)
    mn = fp16(r.amin(-1))                                                             # [V, N, C, G]
    sc = fp16((r.amax(-1) - mn).clamp_min(1e-8)[None] / lev[..., None]).clamp_min(6e-8)   # [nb, V, N, C, G]
    del r
    mn = mn.permute(3, 0, 1, 2).contiguous()
    sc = sc.permute(4, 0, 1, 2, 3).contiguous()
    xt = x.permute(2, 0, 1).contiguous()                                              # [T, N, C]
    first, first_bits = [], []
    for b in bits:                                                                    # token 0: baseline, per-token layout
        cfg = f"int:{b}:32:per_token"
        q0 = quantizers.with_codes(cfg, x4[:, :, :1, :], which, flatten)[0]
        first.append(q0.reshape(N, C))
        first_bits.append(quantizers.stored_bits(cfg, (N, H, 1, d), which, flatten))
    xhat = torch.stack(first)[:, None].expand(nb, V, N, C).contiguous()
    err = ((xhat - xt[0]) ** 2).sum(2).double()
    hist = torch.zeros(nb, V, C, int(2 ** max(bits)), dtype=torch.float64, device=dev)
    ones = torch.ones(nb, V, C, N, dtype=torch.float64, device=dev)
    a = a2[None, :, None, :]
    for t in range(1, T):
        g = t // BLOCK
        pred = a * xhat
        q = torch.minimum(torch.round((xt[t] - pred - mn[g]) / sc[g]).clamp_min_(0.0), lev)
        xhat = pred + q * sc[g] + mn[g]
        e = xhat - xt[t]
        err += (e * e).sum(2)
        hist.scatter_add_(3, q.permute(0, 1, 3, 2).long(), ones)
    return err, hist, first_bits


@torch.no_grad()
def process(xc4, xe4, which, flatten, bits):
    """All coders on one (layer, source). xc4 / xe4: calibration / evaluation tensors [N, H, T, d].
    -> dict(var, lam, rho1, coders={name: dict(D, rate_fixed, rate_ent, ...)}) with per-channel numpy arrays."""
    dev = xe4.device
    Nc, H, T, d = xc4.shape
    Ne, C, G = xe4.shape[0], H * d, T // BLOCK
    assert T % BLOCK == 0, "seq_len must be a multiple of 32 (DCT blocks, block benchmark)"
    out = {}
    t0 = time.time()
    xc, xe = ch(xc4), ch(xe4)

    # ---- statistics: evaluation variance, lag-1 slope on calibration (token 0 excluded), 32-token block covariance
    me = xe.mean((0, 2))
    var = ((xe - me[None, :, None]) ** 2).mean((0, 2)).double()
    mu_c = xc.mean((0, 2))
    x0, x1 = xc[:, :, 1:-1], xc[:, :, 2:]
    x0 = x0 - x0.mean((0, 2))[None, :, None]
    x1 = x1 - x1.mean((0, 2))[None, :, None]
    a_fit = (x0 * x1).mean((0, 2)) / (x0 * x0).mean((0, 2)).clamp_min(1e-30)
    del x0, x1
    mg = ((xc.sum((0, 2)).double() + xe.sum((0, 2)).double()) / ((Nc + Ne) * T)).float()
    cov = torch.zeros(C, BLOCK, BLOCK, dtype=torch.float64, device=dev)
    for x in (xc, xe):
        yb = (x - mg[None, :, None]).reshape(x.shape[0], C, G, BLOCK).permute(1, 3, 0, 2).reshape(C, BLOCK, -1)
        cov += (yb @ yb.transpose(1, 2)).double()
    del yb
    lam = torch.linalg.eigvalsh(cov / ((Nc + Ne) * G)).clamp_min(0.0)
    t0 = tick("stats", t0)

    # ---- 1, 2: baseline and mean removal
    dcal = {}

    def int_family(name, c4, e4, side):
        for b in bits:
            cfg = f"int:{b}:32"
            q, cd, K = quantizers.with_codes(cfg, c4, which, flatten)
            hc = hist_codes(cd, K)
            if name == "base":
                dcal[b] = sse(q, c4) / (Nc * T)
            q, cd, K = quantizers.with_codes(cfg, e4, which, flatten)
            D, he = sse(q, e4) / (Ne * T), hist_codes(cd, K)
            del q, cd
            ce, hin = xent(hc, he)
            fixed = quantizers.stored_bits(cfg, tuple(e4.shape), which, flatten)
            out[f"{name}:b{b}"] = dict(D=D, rate_fixed=fixed, rate_ent=ce + (fixed - b), rate_ins=hin + (fixed - b),
                                       side_bits=side, model_bits=16.0 * C * K)

    int_family("base", xc4, xe4, 0.0)
    t0 = tick("base", t0)
    mu16 = fp16(mu_c).view(1, H, 1, d)
    int_family("mean", xc4 - mu16, xe4 - mu16, 16.0 * C)
    t0 = tick("mean", t0)

    # ---- 3: closed-loop prediction along tokens
    a2 = torch.stack([fp16(a_fit.clamp(-1.0, 1.0)), torch.ones_like(a_fit)])
    _, hc, _ = delta_pass(xc4, which, flatten, a2, bits)
    err, he, first_bits = delta_pass(xe4, which, flatten, a2, bits)
    n_grp = math.ceil(T / BLOCK)
    for i, b in enumerate(bits):
        K = 2 ** b
        for v, name in enumerate(("dfit", "d1")):
            ce, hin = xent(hc[i, v, :, :K], he[i, v, :, :K])
            over = first_bits[i] + META * n_grp                     # first token (payload + metadata) + group metadata
            out[f"{name}:b{b}"] = dict(D=err[i, v] / (Ne * T), rate_fixed=(b * (T - 1) + over) / T,
                                       rate_ent=(ce * (T - 1) + over) / T, rate_ins=(hin * (T - 1) + over) / T,
                                       side_bits=16.0 * C * (v == 0), model_bits=16.0 * C * K)
    del hc, he, err
    t0 = tick("delta", t0)

    # ---- 4a: DCT over aligned blocks of 32 tokens, one step per channel, static parametric entropy model
    M = dct_matrix(BLOCK, dev)
    ctx = lambda x: (x.reshape(x.shape[0], C, G, BLOCK) @ M.T).permute(1, 3, 0, 2).reshape(C * BLOCK, -1)   # [(channel, coefficient), samples]
    model = param_fit(ctx(xc))
    ye = ctx(xe)
    for b in bits:
        step = fp16(torch.sqrt(12.0 * dcal[b]).float()).clamp_min(1e-7)
        st = step.repeat_interleave(BLOCK)[:, None]
        u = ye / st
        q = torch.round(u).clamp_(-QMAX, QMAX)
        D = ((q - u) ** 2).mean(1).double().view(C, BLOCK).mean(1) * step.double() ** 2
        rate = param_bits(q, st, model).view(C, BLOCK).mean(1)
        out[f"dct:m{b}"] = dict(D=D, rate_fixed=float("nan"), rate_ent=rate, side_bits=16.0 * C, model_bits=33.0 * C * BLOCK)
    del ye, u, q
    t0 = tick("dct", t0)

    # ---- 4b: KLT across the coordinates of a head (of a token when heads are flattened); layout [head, coordinate, samples]
    Hg, dg = (1, C) if flatten else (H, d)
    gc, ge = xc.reshape(Nc, Hg, dg, T).permute(1, 2, 0, 3).reshape(Hg, dg, Nc * T), xe.reshape(Ne, Hg, dg, T).permute(1, 2, 0, 3).reshape(Hg, dg, Ne * T)
    mu = gc.mean(2, keepdim=True)
    y = gc - mu
    U = fp16(torch.linalg.eigh((y @ y.transpose(1, 2)).double() / (Nc * T)).eigenvectors.float())           # [Hg, dg, dg], columns
    mu = fp16(mu)
    del y
    yc, ye = (U.transpose(1, 2) @ (gc - mu)).reshape(C, -1), (U.transpose(1, 2) @ (ge - mu)).reshape(C, -1)
    model = param_fit(yc)
    per_head = lambda v: v.reshape(Hg, dg).mean(1).repeat_interleave(dg)            # a head's rate, given to its channels
    for b in bits:
        step = fp16(torch.sqrt(12.0 * dcal[b].view(Hg, dg).mean(1)).float()).clamp_min(1e-7).repeat_interleave(dg)[:, None]
        qc = torch.round(yc / step).clamp_(-QMAX, QMAX)
        qe = torch.round(ye / step).clamp_(-QMAX, QMAX)
        e = U @ (qe * step).view(Hg, dg, -1) + mu - ge
        D = (e * e).mean(2).double().reshape(C)
        ce, hin, entries = window_xent(qc, qe)
        out[f"pca:m{b}"] = dict(D=D, rate_fixed=float("nan"), rate_ent=per_head(ce), rate_ins=per_head(hin),
                                rate_ent_param=per_head(param_bits(qe, step, model)), side_bits=16.0 * Hg * (dg * dg + dg + 1),
                                model_bits=16.0 * entries)
    del yc, ye, qc, qe, e, gc, ge
    tick("pca", t0)

    npy = lambda v: v.detach().cpu().numpy().astype(np.float64) if torch.is_tensor(v) else v
    return dict(var=npy(var), lam=npy(lam), rho1=npy(a_fit), coders={k: {kk: npy(vv) for kk, vv in r.items()} for k, r in out.items()})


def process_chunked(xc4, xe4, which, flatten, bits, max_elems):
    """Heads are independent for every coder, so they are processed in chunks that fit in memory."""
    N, H, T, d = xe4.shape
    hc = H if flatten else max(1, min(H, int(max_elems // (max(N, xc4.shape[0]) * T * d))))
    parts = [process(xc4[:, h:h + hc], xe4[:, h:h + hc], which, flatten, bits) for h in range(0, H, hc)]
    if len(parts) == 1:
        return parts[0]
    o = {k: np.concatenate([p[k] for p in parts]) for k in ("var", "lam", "rho1")}
    o["coders"] = {}
    for name in parts[0]["coders"]:
        r = {}
        for kk, v in parts[0]["coders"][name].items():
            vs = [p["coders"][name][kk] for p in parts]
            r[kk] = np.concatenate(vs) if isinstance(v, np.ndarray) else (float(np.sum(vs)) if kk.endswith("_bits") else v)
        o["coders"][name] = r
    return o


# ------------------------------------------------------------------------------------------------ benchmarks
def rwf(lam, D):
    """Reverse water-filling: lam [n, m] eigenvalues, D [n] mean distortion -> rate [n] in bits per sample."""
    lam = np.maximum(lam, 1e-30)
    lo, hi = np.zeros(len(D)), lam.max(1).copy()
    for _ in range(64):
        th = 0.5 * (lo + hi)
        up = np.minimum(th[:, None], lam).mean(1) > D
        hi, lo = np.where(up, th, hi), np.where(up, lo, th)
    th = np.maximum(0.5 * (lo + hi), 1e-300)
    R = np.maximum(0.5 * np.log2(lam / th[:, None]), 0.0).mean(1)
    return np.where(D >= lam.mean(1), 0.0, R)


_AR1 = {}


def ar1_rd(rho, D):
    """Rate-distortion function of the unit-variance Gaussian AR(1) source (bits per sample), reverse water-filling on
    its power spectrum; equals 0.5 log2((1 - rho^2) / D) for D <= (1 - rho) / (1 + rho)."""
    if rho not in _AR1:
        w = (np.arange(4096) + 0.5) * np.pi / 4096
        S = (1 - rho ** 2) / (1 - 2 * rho * np.cos(w) + rho ** 2)
        th = np.exp(np.linspace(np.log(1e-9), np.log(S.max()), 3000))
        _AR1[rho] = (np.minimum(th[:, None], S[None, :]).mean(1), np.maximum(0.5 * np.log2(S[None, :] / th[:, None]), 0.0).mean(1))
    return np.interp(D, *_AR1[rho])


def summarize(res, layer, n_numbers_per_token):
    """res: merged per-channel results of one source. -> {coder: summary}, and per-channel benchmark arrays."""
    var, lam, rho1 = res["var"], res["lam"], res["rho1"]
    deep = layer >= 1
    pct = lambda m: float(100.0 * np.mean(m))
    summ, arrays = {}, {}
    for name, r in res["coders"].items():
        D = np.maximum(r["D"], 1e-300)
        RG, Rb = 0.5 * np.log2(var / D), rwf(lam, D)
        s = dict(nmse_all=float(D.sum() / var.sum()), nmse_deep=float(D[deep].sum() / var[deep].sum()) if deep.any() else None,
                 rate_fixed=float(r["rate_fixed"]), rate_ent=float(r["rate_ent"].mean()), mean_RG=float(RG.mean()), mean_Rblk=float(Rb.mean()),
                 pct_below_RG_fixed=pct(r["rate_fixed"] < RG), pct_below_Rblk_fixed=pct(r["rate_fixed"] < Rb),
                 pct_below_RG_ent=pct(r["rate_ent"] < RG), pct_below_Rblk_ent=pct(r["rate_ent"] < Rb),
                 side_bits=float(r["side_bits"]), model_bits=float(r["model_bits"]),
                 side_bits_per_number_ctx4096=float(r["side_bits"] / (CTX_TOKENS * n_numbers_per_token)),
                 model_bits_per_number_ctx4096=float(r["model_bits"] / (CTX_TOKENS * n_numbers_per_token)))
        if deep.any() and not deep.all():                            # the same percentages without the first layer
            s.update(rate_ent_deep=float(r["rate_ent"][deep].mean()),
                     pct_below_RG_fixed_deep=pct((r["rate_fixed"] < RG)[deep]), pct_below_Rblk_fixed_deep=pct((r["rate_fixed"] < Rb)[deep]),
                     pct_below_RG_ent_deep=pct((r["rate_ent"] < RG)[deep]), pct_below_Rblk_ent_deep=pct((r["rate_ent"] < Rb)[deep]))
        if np.isnan(r["rate_fixed"]):
            for k in ("rate_fixed", "pct_below_RG_fixed", "pct_below_Rblk_fixed", "pct_below_RG_fixed_deep", "pct_below_Rblk_fixed_deep"):
                if k in s:
                    s[k] = None
        for k in ("rate_ins", "rate_ent_param"):
            if k in r:
                s[k] = float(r[k].mean())
        below = r["rate_ent"] < RG                                   # the hypothesis: channels below R_G vary slowly
        s["median_rho1_below_RG_ent"] = float(np.median(rho1[below])) if below.any() else None
        s["median_rho1_not_below_RG_ent"] = float(np.median(rho1[~below])) if (~below).any() else None
        if not np.isnan(r["rate_fixed"]):
            below = r["rate_fixed"] < RG
            s["median_rho1_below_RG_fixed"] = float(np.median(rho1[below])) if below.any() else None
        summ[name] = s
        arrays[name] = dict(D=D, rate_ent=r["rate_ent"], RG=RG, Rblk=Rb, **{k: r[k] for k in ("rate_ins", "rate_ent_param") if k in r})
    return summ, arrays


def table(title, summ):
    f = lambda v, w=7, p=3: (" " * (w - 1) + "-") if v is None else f"{v:{w}.{p}f}"
    print(f"\n{title}\n{'coder':10s} {'NMSE all':>10s} {'NMSE deep':>10s} {'R fixed':>7s} {'R ent':>7s} {'R_G':>7s} {'R_blk':>7s} "
          f"{'%<R_G fix':>9s} {'ent':>6s} {'%<R_blk fix':>11s} {'ent':>6s} {'side b/num':>10s}")
    for name, s in summ.items():
        e = lambda v: "         -" if v is None else f"{v:10.3e}"
        print(f"{name:10s} {e(s['nmse_all'])} {e(s['nmse_deep'])} {f(s['rate_fixed'])} {f(s['rate_ent'])} {f(s['mean_RG'])} {f(s['mean_Rblk'])} "
              f"{f(s['pct_below_RG_fixed'], 9, 2)} {f(s['pct_below_RG_ent'], 6, 2)} {f(s['pct_below_Rblk_fixed'], 11, 2)} "
              f"{f(s['pct_below_Rblk_ent'], 6, 2)} {f(s['side_bits_per_number_ctx4096'], 10, 4)}", flush=True)


def clean(o):
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.integer):
        return int(o)
    return o


def save(path, meta, results, arrays):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    json.dump(clean(dict(meta=meta, results=results)), open(path, "w"), indent=1)
    np.savez_compressed(os.path.splitext(path)[0] + ".npz", **{k: np.asarray(v, dtype=np.float32) for k, v in arrays.items()})
    print(f"wrote {path} and {os.path.splitext(path)[0]}.npz", flush=True)


# ------------------------------------------------------------------------------------------------ synthetic control
def run_synthetic(a):
    dev = a.device
    H, d, T, Nc, Ne = 16, 64, a.seq_len, a.n_cal, a.n_eval                       # 1,024 independent channels
    results, arrays = {}, {}
    for i, rho in enumerate(a.rhos):
        g = torch.Generator().manual_seed(a.seed + i)
        w = torch.randn(Nc + Ne, H, T, d, generator=g)
        x = torch.empty_like(w)
        x[:, :, 0] = w[:, :, 0]
        for t in range(1, T):
            x[:, :, t] = rho * x[:, :, t - 1] + math.sqrt(1 - rho * rho) * w[:, :, t]
        del w
        x = x.to(dev)
        for which, src in (("k", "K"), ("v", "V")):
            t0 = time.time()
            res = process_chunked(x[:Nc], x[Nc:], which, False, a.bits, a.max_elems)
            summ, arr = summarize(res, np.zeros(H * d, dtype=np.int64), H * d)
            for name, s in summ.items():
                D = arr[name]["D"]
                r_mem, r_true = 0.5 * np.log2(1.0 / D), ar1_rd(rho, D)            # per channel, known unit variance
                s["nmse_true_var"] = float(D.mean())
                s["R_memoryless"] = float(r_mem.mean())
                s["R_ar1"] = float(r_true.mean())
                s["R_ar1_closed_form_at_mean_D"] = float(0.5 * np.log2((1 - rho ** 2) / D.mean())) if D.mean() <= (1 - rho) / (1 + rho) else None
                re = arr[name]["rate_ent"]
                s["ent_below_memoryless"] = bool(re.mean() < r_mem.mean())
                s["ent_margin_over_ar1"] = float(re.mean() - r_true.mean())
                s["pct_channels_ent_below_ar1"] = float(100 * np.mean(re < r_true))
                s["min_channel_margin_ent_over_ar1"] = float((re - r_true).min())
                if s["rate_fixed"] is not None:
                    s["fixed_below_memoryless"] = bool(s["rate_fixed"] < r_mem.mean())
                    s["fixed_margin_over_ar1"] = float(s["rate_fixed"] - r_true.mean())
                    s["pct_channels_fixed_below_ar1"] = float(100 * np.mean(s["rate_fixed"] < r_true))
                arrays.update({f"rho{rho}|{src}|{name}|{k}": v for k, v in arr[name].items()})
            arrays[f"rho{rho}|{src}|var"] = res["var"]; arrays[f"rho{rho}|{src}|lam"] = res["lam"]; arrays[f"rho{rho}|{src}|rho1"] = res["rho1"]
            results[f"rho{rho}|{src}"] = summ
            table(f"AR(1) rho = {rho}, layout of the {'keys (groups along tokens)' if which == 'k' else 'values (groups along dims)'}; "
                  f"median fitted slope {np.median(res['rho1']):.3f} ({time.time() - t0:.0f}s)", summ)
            print(f"{'coder':10s} {'D':>10s} {'R fixed':>7s} {'R ent':>7s} {'R_mem':>7s} {'R_AR1':>7s}  below memoryless (fixed/ent)   % channels below R_AR1 (fixed/ent)")
            for name, s in summ.items():
                ff = lambda v: "      -" if v is None else f"{v:7.3f}"
                print(f"{name:10s} {s['nmse_true_var']:10.3e} {ff(s['rate_fixed'])} {ff(s['rate_ent'])} {s['R_memoryless']:7.3f} {s['R_ar1']:7.3f}  "
                      f"{str(s.get('fixed_below_memoryless', '-')):>5s}/{str(s['ent_below_memoryless']):5s}              "
                      f"{ff(s.get('pct_channels_fixed_below_ar1'))}/{ff(s['pct_channels_ent_below_ar1'])}", flush=True)
        del x
    bad = [(k, n) for k, summ in results.items() for n, s in summ.items()
           if s["ent_margin_over_ar1"] < 0 or (s.get("fixed_margin_over_ar1") is not None and s["fixed_margin_over_ar1"] < 0)]
    chk = [abs(float(ar1_rd(r, np.array([0.5 * (1 - r) / (1 + r)]))[0]) - 0.5 * np.log2((1 - r * r) / (0.5 * (1 - r) / (1 + r)))) for r in a.rhos]
    meta = dict(mode="synthetic", rhos=a.rhos, channels=H * d, n_cal=Nc, n_eval=Ne, seq_len=T, bits=a.bits, seed=a.seed, argv=sys.argv,
                mean_rate_below_true_ar1_rd=[f"{k}|{n}" for k, n in bad], numeric_vs_closed_form_ar1_rd_max_abs_diff_bits=max(chk),
                timing_s=TIMES, torch=torch.__version__)
    print(f"\ncoder/settings whose mean rate is below the AR(1) rate-distortion function: {bad if bad else 'none'}; "
          f"numeric R(D) vs closed form: max |diff| {max(chk):.2e} bits")
    save(a.out, meta, results, arrays)


# ------------------------------------------------------------------------------------------------ models
def get_split(be, a, T):
    """Calibration and evaluation sequences from disjoint documents (split by a hash of the document id)."""
    n_req = 2 * (a.n_cal + a.n_eval) + 64
    while True:
        if a.dataset == "tinystories_stream":
            seqs, meta = be.orig_windows(n_req, T)
        else:
            seqs, meta = text_sources.get_sequences(a.dataset, be.encode_batch, n_req, T, a.seed, a.corpora)
        half = np.array([(zlib.crc32(m[0].encode()) >> 8) & 1 for m in meta])
        ic, ie = np.nonzero(half == 0)[0][:a.n_cal], np.nonzero(half == 1)[0][:a.n_eval]
        if (len(ic) == a.n_cal and len(ie) == a.n_eval) or len(seqs) < n_req:
            break
        n_req *= 2
    seqs = torch.as_tensor(np.asarray(seqs), dtype=torch.long)
    dc, de = [meta[i][0] for i in ic], [meta[i][0] for i in ie]
    assert not set(dc) & set(de)
    return seqs[ic], seqs[ie], dc, de


def run_model(a):
    t_start = time.time()
    tiny = a.model == "tiny"
    dev = "cpu" if tiny else a.device
    be = stream_stats.Tiny(a.ckpt, a.tok, a.stream, a.starts) if tiny else stream_stats.HF(a.model, a.dtype, dev)
    L, H, d, T = be.L, be.H, be.d, a.seq_len
    C = H * d
    if be.max_len and T > be.max_len:
        raise SystemExit(f"{a.model}: {T} tokens exceed the context window of {be.max_len}")
    sc, se, dc, de = get_split(be, a, T)
    Nc, Ne = len(sc), len(se)
    if Nc == 0 or Ne == 0:
        raise SystemExit("not enough documents with seq_len tokens")
    per_pass = max(1, int(a.mem_gb * 2 ** 30 // ((Nc + Ne) * T * C * 4 * 2)))        # layers whose cache is held at once
    print(f"{be.name} on {a.dataset}: {Nc} calibration + {Ne} evaluation sequences x {T} tokens from {len(set(dc))} + {len(set(de))} "
          f"disjoint documents; {L} layers x {C} channels per source; {per_pass} layers per forward pass; "
          f"setup {time.time() - t_start:.0f}s", flush=True)
    merged = {w: dict(var=[], lam=[], rho1=[], coders={}) for w in "KV"}
    t_fwd = 0.0
    for l0 in range(0, L, per_pass):
        ls = list(range(l0, min(L, l0 + per_pass)))
        store = {(l, w): [] for l in ls for w in "KV"}
        t0 = time.time()
        for seqs in (sc, se):
            for i in range(0, len(seqs), a.batch):
                kv = be.kv(seqs[i:i + a.batch])
                for l in ls:
                    store[(l, "K")].append(kv[l][0].float()); store[(l, "V")].append(kv[l][1].float())
                del kv
        t_fwd += time.time() - t0
        print(f"  layers {ls[0]}..{ls[-1]}: forward {time.time() - t0:.0f}s", flush=True)
        nbc = math.ceil(Nc / a.batch)
        for l in ls:
            for w in "KV":
                parts = store.pop((l, w))
                xc4, xe4 = torch.cat(parts[:nbc]), torch.cat(parts[nbc:])
                del parts
                res = process_chunked(xc4, xe4, w.lower(), be.flatten, a.bits, a.max_elems)
                del xc4, xe4
                m = merged[w]
                for k in ("var", "lam", "rho1"):
                    m[k].append(res[k])
                for name, r in res["coders"].items():
                    mm = m["coders"].setdefault(name, {})
                    for kk, v in r.items():
                        mm.setdefault(kk, []).append(v)
            print(f"  layer {l} done ({time.time() - t_start:.0f}s)", flush=True)
    layer = np.repeat(np.arange(L), C)
    results, arrays = {}, {}
    for w in "KV":
        m = merged[w]
        res = {k: np.concatenate(m[k]) for k in ("var", "lam", "rho1")}
        res["coders"] = {name: {kk: (np.concatenate(v) if isinstance(v[0], np.ndarray) else (float(np.sum(v)) if kk.endswith("_bits") else v[0]))
                                for kk, v in r.items()} for name, r in m["coders"].items()}
        summ, arr = summarize(res, layer, L * C)
        results[w] = summ
        for k in ("var", "lam", "rho1"):
            arrays[f"{w}|{k}"] = res[k]
        for name, r in arr.items():
            arrays.update({f"{w}|{name}|{k}": v for k, v in r.items()})
        table(f"{be.name} / {a.dataset} / {'keys' if w == 'K' else 'values'}: {L * C} channels, median lag-1 slope {np.median(res['rho1']):.3f}", summ)
    arrays["layer"] = layer
    meta = dict(model=be.name, dataset=a.dataset, n_cal=Nc, n_eval=Ne, seq_len=T, n_layers=L, n_kv_heads=H, head_dim=d, flatten_heads=be.flatten,
                bits=a.bits, seed=a.seed, dtype=a.dtype, device=str(dev), calibration_documents=dc, evaluation_documents=de,
                channels_per_source=L * C, elapsed_s=time.time() - t_start, forward_s=t_fwd, timing_s=TIMES, argv=sys.argv, torch=torch.__version__,
                notes="rates in bits per cached number (payload + per-group metadata); static side information and entropy tables separate")
    print(f"elapsed {time.time() - t_start:.0f}s (forward {t_fwd:.0f}s; coders {', '.join(f'{k} {v:.0f}s' for k, v in TIMES.items())})")
    save(a.out, meta, results, arrays)


def main():
    import memcap
    memcap.apply()
    P = os.path.normpath(os.path.join(HERE, "..", "..", "..", "scratch-2026-11-11-6e2b3a", "es250_project", "data"))
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--model", default=None, help="Hugging Face id, or 'tiny'")
    ap.add_argument("--dataset", default="wikitext2")
    ap.add_argument("--corpora", default=os.path.join(HERE, "..", "data", "corpora"))
    ap.add_argument("--n_cal", type=int, default=64)
    ap.add_argument("--n_eval", type=int, default=64)
    ap.add_argument("--seq_len", type=int, default=512)
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--out", required=True)
    ap.add_argument("--bits", type=int, nargs="+", default=[2, 3, 4, 5, 6, 8])
    ap.add_argument("--rhos", type=float, nargs="+", default=[0.0, 0.5, 0.9, 0.95])
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--seed", type=int, default=20261211)
    ap.add_argument("--mem_gb", type=float, default=3.5, help="memory for the cached K and V of the layers held at once")
    ap.add_argument("--max_elems", type=float, default=8e6, help="numbers per split processed at once (heads are chunked)")
    ap.add_argument("--ckpt", default=os.path.join(P, "tinyllamas", "stories260K", "stories260K.bin"))
    ap.add_argument("--tok", default=os.path.join(HERE, "..", "third_party", "stories260K", "tok512.bin"))
    ap.add_argument("--stream", default=os.path.join(P, "tinystories", "valid_tok512_stream.npy"))
    ap.add_argument("--starts", default=os.path.join(P, "tinystories", "valid_tok512_starts.npy"))
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    if a.synthetic:
        run_synthetic(a)
    elif a.model:
        run_model(a)
    else:
        raise SystemExit("give --synthetic or --model")


if __name__ == "__main__":
    with torch.no_grad():
        main()
