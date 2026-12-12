"""
Phase 1 (11 December 2026): validation of the entropy-deficit estimator on sources with known answers.

The quantity estimated in the project is, per channel,
    J = h(N(0, var X)) - h(X)   [bits]  >= 0,
computed on standardized samples z = (x - mean) / sd as  J = (reference - H_hat(z)) / ln 2.

Estimators (all on column-sorted standardized samples, entropy in nats):
  impl        the project's estimator exactly as in cache_stats.py: Vasicek m-spacing with m = round(sqrt(n)),
              indices clamped at the ends, spacings floored at 1e-30, minus the same estimator on 8 columns of
              standardized N(0,1) samples (seed 12345) of the same n
  vasicek     the same spacing estimator, raw (reference = 0.5 ln(2 pi e)); also with m/2 and 2m
  ebrahimi    Ebrahimi-Pflughoeft-Soofi boundary-corrected spacing estimator, same m
  knn4        Kozachenko-Leonenko nearest-neighbour estimator, k = 4
  kde         Gaussian-kernel density, Silverman bandwidth, resubstitution, evaluated on a fine grid by FFT
  hist        histogram plug-in, Freedman-Diaconis bin width, Miller-Madow correction
"Calibrated" versions subtract the mean raw estimate on i.i.d. Gaussian samples of the same n (many replicates).

Sources: i.i.d. Gaussian, uniform, Laplace, Student-t, generalized Gaussian, two-component Gaussian mixture;
Gaussian AR(1) sequences (and Laplace / uniform marginals through a Gaussian copula) laid out as S sequences
of T tokens, optionally keeping only a few random positions per sequence; a per-sequence random offset;
Gaussian samples rounded to float32 / float16 / bfloat16 / a uniform grid, with and without dither.

  python estimator_validation.py --out ../results/estimator_validation --workers 8
Each configuration is written to <out>/raw/<name>.npz as soon as it finishes; a rerun skips finished ones.
"""
import argparse, hashlib, json, math, os, sys, time
import numpy as np
from scipy import special, signal, integrate

LN2 = math.log(2.0)
H_N = 0.5 * math.log(2 * math.pi * math.e)


# ------------------------------------------------------------------------------------------------ estimators
def vasicek(zs, m):
    """Exactly cache_stats.vasicek: mean over i of log( n/(2m) * (z_(i+m) - z_(i-m)) ), indices clamped."""
    n = zs.shape[0]
    hi = np.minimum(np.arange(n) + m, n - 1)
    lo = np.maximum(np.arange(n) - m, 0)
    return np.log(np.maximum(zs[hi] - zs[lo], 1e-30) * (n / (2.0 * m))).mean(0)


def gauss_ref_impl(n, m):
    """Exactly cache_stats.gauss_ref."""
    g = np.random.default_rng(12345).standard_normal((n, 8))
    g = (g - g.mean(0)) / g.std(0)
    return float(vasicek(np.sort(g, axis=0), m).mean())


def ebrahimi(zs, m):
    n = zs.shape[0]
    i = np.arange(1, n + 1)
    c = np.where(i <= m, 1 + (i - 1) / m, np.where(i >= n - m + 1, 1 + (n - i) / m, 2.0))
    hi = np.minimum(np.arange(n) + m, n - 1)
    lo = np.maximum(np.arange(n) - m, 0)
    return np.log(np.maximum(zs[hi] - zs[lo], 1e-30) * (n / (c[:, None] * m))).mean(0)


def knn(zs, k=4):
    n, R = zs.shape
    out = np.empty(R)
    for c0 in range(0, R, 8):
        z = zs[:, c0:c0 + 8]
        D = np.full((2 * k,) + z.shape, np.inf)
        for j in range(1, k + 1):
            D[2 * j - 2, j:] = z[j:] - z[:-j]
            D[2 * j - 1, :-j] = z[j:] - z[:-j]
        eps = np.partition(D, k - 1, axis=0)[k - 1]
        out[c0:c0 + 8] = special.digamma(n) - special.digamma(k) + math.log(2.0) + np.log(np.maximum(eps, 1e-300)).mean(0)
    return out


def kde(zs):
    n, R = zs.shape
    out = np.empty(R)
    for c in range(R):
        z = zs[:, c]
        h = 0.9 * min(1.0, (z[int(0.75 * n)] - z[int(0.25 * n)]) / 1.349) * n ** (-0.2)
        h = max(h, 1e-6)
        lo, hi = z[0] - 4 * h, z[-1] + 4 * h
        G = int(min(1 << 23, max(1 << 14, 2 ** math.ceil(math.log2((hi - lo) / (h / 8))))))
        d = (hi - lo) / (G - 1)
        pos = (z - lo) / d
        i0 = np.minimum(np.floor(pos).astype(np.int64), G - 2)
        w = pos - i0
        grid = np.bincount(i0, weights=1 - w, minlength=G) + np.bincount(i0 + 1, weights=w, minlength=G)
        L = int(math.ceil(4 * h / d))
        kern = np.exp(-0.5 * (np.arange(-L, L + 1) * d / h) ** 2) / (h * math.sqrt(2 * math.pi))
        f = signal.fftconvolve(grid, kern, mode="same") / n
        fi = f[i0] * (1 - w) + f[i0 + 1] * w
        out[c] = -np.log(np.maximum(fi, 1e-300)).mean()
    return out


def hist(zs):
    n, R = zs.shape
    out = np.empty(R)
    for c in range(R):
        z = zs[:, c]
        d = max(2 * (z[int(0.75 * n)] - z[int(0.25 * n)]) * n ** (-1.0 / 3), 1e-9)
        cnt = np.bincount(np.floor((z - z[0]) / d).astype(np.int64))
        cnt = cnt[cnt > 0]
        p = cnt / n
        out[c] = -(p * np.log(p)).sum() + math.log(d) + (len(cnt) - 1) / (2.0 * n)
    return out


def all_estimates(x):
    """x [n, R] raw samples -> dict of J in bits per column, plus the fraction of distinct values."""
    n = x.shape[0]
    sd = x.std(0)
    zs = np.sort((x - x.mean(0)) / np.where(sd > 0, sd, 1.0), axis=0)
    m = max(2, int(round(math.sqrt(n))))
    o = {}
    hv = vasicek(zs, m)
    o["impl"] = (gauss_ref_impl(n, m) - hv) / LN2
    o["vasicek"] = (H_N - hv) / LN2
    o["vasicek_halfm"] = (H_N - vasicek(zs, max(2, m // 2))) / LN2
    o["vasicek_2m"] = (H_N - vasicek(zs, 2 * m)) / LN2
    o["ebrahimi"] = (H_N - ebrahimi(zs, m)) / LN2
    o["knn4"] = (H_N - knn(zs)) / LN2
    o["kde"] = (H_N - kde(zs)) / LN2
    o["hist"] = (H_N - hist(zs)) / LN2
    o["distinct"] = ((np.diff(zs, axis=0) != 0).sum(0) + 1) / n
    return o


# ------------------------------------------------------------------------------------------------ sources
def true_J(dist, p):
    """Entropy deficit in bits of the unit-variance version of the distribution."""
    if dist == "gauss":
        return 0.0
    if dist == "uniform":
        return (H_N - math.log(math.sqrt(12.0))) / LN2
    if dist == "laplace":
        return (H_N - (1 + math.log(math.sqrt(2.0)))) / LN2
    if dist == "t":
        nu = p
        h = (nu + 1) / 2 * (special.digamma((nu + 1) / 2) - special.digamma(nu / 2)) + math.log(math.sqrt(nu) * special.beta(nu / 2, 0.5))
        return (H_N - (h - 0.5 * math.log(nu / (nu - 2)))) / LN2
    if dist == "gg":
        b = p
        a = math.sqrt(special.gamma(1 / b) / special.gamma(3 / b))
        return (H_N - (1 / b + math.log(2 * a * special.gamma(1 / b) / b))) / LN2
    if dist == "mix":                                           # 0.5 N(-a, s^2) + 0.5 N(a, s^2), a/s = p, variance 1
        s = 1 / math.sqrt(1 + p * p); a = p * s
        f = lambda t: 0.5 * (math.exp(-0.5 * ((t - a) / s) ** 2) + math.exp(-0.5 * ((t + a) / s) ** 2)) / (s * math.sqrt(2 * math.pi))
        h = integrate.quad(lambda t: -f(t) * math.log(f(t)) if f(t) > 0 else 0.0, -12, 12, limit=400)[0]
        return (H_N - h) / LN2
    raise ValueError(dist)


def draw_iid(rng, dist, p, shape):
    if dist == "gauss":
        return rng.standard_normal(shape)
    if dist == "uniform":
        return rng.random(shape)
    if dist == "laplace":
        return rng.laplace(size=shape)
    if dist == "t":
        return rng.standard_t(p, size=shape)
    if dist == "gg":
        return rng.choice([-1.0, 1.0], size=shape) * rng.gamma(1.0 / p, size=shape) ** (1.0 / p)
    if dist == "mix":
        return rng.standard_normal(shape) + p * rng.choice([-1.0, 1.0], size=shape)
    raise ValueError(dist)


def draw_seq(rng, c, Rc):
    """S sequences of T tokens per replicate -> [S * keep, Rc]."""
    S, T, keep = c["S"], c["T"], c["keep"]
    if c["kind"] == "ar1":
        rho = c["rho"]
        if rho > 0:
            burn = int(min(3000, math.ceil(-16.0 / math.log(rho))))
            e = rng.standard_normal((T + burn, S * Rc))
            g = signal.lfilter([math.sqrt(1 - rho * rho)], [1.0, -rho], e, axis=0)[burn:]
        else:
            g = rng.standard_normal((T, S * Rc))
    else:                                                       # per-sequence random offset
        icc = c["icc"]
        g = math.sqrt(icc) * rng.standard_normal((1, S * Rc)) + math.sqrt(1 - icc) * rng.standard_normal((T, S * Rc))
    if keep < T:                                                # a few random positions per sequence
        idx = np.argsort(rng.random((T, S * Rc)), axis=0)[:keep]
        g = np.take_along_axis(g, idx, axis=0)
    marg = c.get("dist", "gauss")
    if marg == "laplace":
        g = -np.sign(g) * (LN2 + special.log_ndtr(-np.abs(g))) / math.sqrt(2.0)
    elif marg == "uniform":
        g = special.ndtr(g)
    return g.reshape(keep, S, Rc).transpose(1, 0, 2).reshape(S * keep, Rc)


def draw_round(rng, c, Rc):
    x = c["mu"] + rng.standard_normal((c["n"], Rc))
    mode = c["mode"]
    if mode == "f32":
        y = x.astype(np.float32); q = np.spacing(np.abs(y)).astype(np.float64); y = y.astype(np.float64)
    elif mode == "f16":
        y = x.astype(np.float16); q = np.spacing(np.abs(y)).astype(np.float64); y = y.astype(np.float64)
    elif mode == "bf16":
        v = x.astype(np.float32).view(np.uint32)
        y = ((v + np.uint32(0x8000)) & np.uint32(0xFFFF0000)).view(np.float32).astype(np.float64)
        q = 2.0 ** (np.floor(np.log2(np.maximum(np.abs(y), 1e-30))) - 7)
    else:
        d = float(mode.split(":")[1]); y = np.round(x / d) * d; q = np.full_like(y, d)
    if c["dither"]:
        y = y + (rng.random(y.shape) - 0.5) * q
    return y


def configs():
    cs = []
    dists = [("gauss", None), ("uniform", None), ("laplace", None)] + [("t", v) for v in (3, 5, 7, 10, 15, 30)] \
        + [("gg", b) for b in (1.5, 1.7, 2.5, 3.0, 4.0)] + [("mix", s) for s in (1.0, 1.5, 2.0)]
    for n in (1536, 12288, 24576, 65536, 131072, 204800):
        for d, p in dists:
            cs.append(dict(name=f"iid_{d}{'' if p is None else p}_n{n}", kind="iid", dist=d, p=p, n=n,
                           R=200 if n <= 24576 else 100))
    structs = [(48, 256, 256), (400, 512, 512), (256, 512, 512), (1024, 512, 128), (4096, 512, 32)]
    for S, T, keep in structs:
        R = 200 if S * keep <= 24576 else (100 if keep == T else 40)
        for rho in (0.0, 0.25, 0.5, 0.75, 0.9, 0.95):
            for marg in ("gauss", "laplace", "uniform"):
                cs.append(dict(name=f"ar1_{marg}_rho{rho}_S{S}_T{T}_keep{keep}", kind="ar1", dist=marg, p=None, rho=rho,
                               S=S, T=T, keep=keep, n=S * keep, R=R))
    for S, T, keep in [(48, 256, 256), (256, 512, 512), (4096, 512, 32)]:
        for icc in (0.1, 0.3, 0.5):
            cs.append(dict(name=f"offset_icc{icc}_S{S}_T{T}_keep{keep}", kind="offset", dist="gauss", p=None, icc=icc,
                           S=S, T=T, keep=keep, n=S * keep, R=200 if S * keep <= 24576 else 60))
    for n in (12288, 131072):
        for mu in (0.0, 5.0):
            for mode in ("f32", "f16", "bf16", "grid:0.003", "grid:0.01", "grid:0.03", "grid:0.1"):
                for dither in (False, True):
                    cs.append(dict(name=f"round_{mode.replace(':', '')}_mu{mu}_dither{int(dither)}_n{n}", kind="round", dist="gauss",
                                   p=None, mu=mu, mode=mode, dither=dither, n=n, R=100 if n <= 24576 else 50))
    return cs


def run(c, out):
    path = os.path.join(out, "raw", c["name"] + ".npz")
    if os.path.exists(path):
        return c["name"], 0.0
    t0 = time.time()
    rng = np.random.default_rng(int(hashlib.sha256(c["name"].encode()).hexdigest()[:12], 16))
    acc = {}
    chunk = 20 if c["n"] <= 131072 else 10
    if c["kind"] in ("ar1", "offset") and c["keep"] < c["T"]:
        chunk = 4
    for r0 in range(0, c["R"], chunk):
        Rc = min(chunk, c["R"] - r0)
        if c["kind"] == "iid":
            x = draw_iid(rng, c["dist"], c["p"], (c["n"], Rc))
        elif c["kind"] == "round":
            x = draw_round(rng, c, Rc)
        else:
            x = draw_seq(rng, c, Rc)
        for k, v in all_estimates(x).items():
            acc.setdefault(k, []).append(v)
    res = {k: np.concatenate(v) for k, v in acc.items()}
    tmp = path + ".tmp.npz"
    np.savez(tmp, config=json.dumps(c), J_true=true_J(c["dist"], c["p"]), **res)
    os.replace(tmp, path)
    return c["name"], time.time() - t0


def _run(args):
    return run(*args)


def summarize(out):
    cs = configs()
    rows, raw = [], {}
    for c in cs:
        path = os.path.join(out, "raw", c["name"] + ".npz")
        if os.path.exists(path):
            z = np.load(path)
            raw[c["name"]] = (c, {k: z[k] for k in z.files if k not in ("config", "J_true")}, float(z["J_true"]))
    ests = ["impl", "vasicek", "vasicek_halfm", "vasicek_2m", "ebrahimi", "knn4", "kde", "hist"]
    cal = {}                                                    # mean raw estimate on i.i.d. Gaussian samples, per n
    for name, (c, r, jt) in raw.items():
        if c["kind"] == "iid" and c["dist"] == "gauss":
            cal[c["n"]] = {e: float(np.mean(r[e])) for e in ests}
    for name, (c, r, jt) in raw.items():
        for e in ests:
            v = r[e]
            v = v[np.isfinite(v)]
            for tag, vv in (("raw", v), ("cal", v - cal[c["n"]][e] if c["n"] in cal else None)):
                if vv is None or (e == "impl" and tag == "cal") or len(vv) == 0:
                    continue
                bias = float(vv.mean() - jt)
                rows.append(dict(config=name, kind=c["kind"], dist=c["dist"], p=c.get("p"), n=c["n"], rho=c.get("rho"),
                                 icc=c.get("icc"), S=c.get("S"), T=c.get("T"), keep=c.get("keep"), mode=c.get("mode"),
                                 mu=c.get("mu"), dither=c.get("dither"), estimator=e, variant=tag, J_true=jt, R=int(len(vv)),
                                 mean=float(vv.mean()), bias=bias, sd=float(vv.std(ddof=1)),
                                 rmse=float(math.sqrt(bias ** 2 + vv.var(ddof=1))), se_mean=float(vv.std(ddof=1) / math.sqrt(len(vv))),
                                 distinct=float(np.mean(r["distinct"]))))
    json.dump(dict(rows=rows, gaussian_iid_mean_raw=cal, n_configs_done=len(raw), n_configs=len(cs)),
              open(os.path.join(out, "summary.json"), "w"), indent=1)
    import csv
    with open(os.path.join(out, "summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--only", default=None, help="substring filter on configuration names")
    ap.add_argument("--summarize", action="store_true")
    a = ap.parse_args()
    os.makedirs(os.path.join(a.out, "raw"), exist_ok=True)
    if not a.summarize:
        cs = [c for c in configs() if a.only is None or a.only in c["name"]]
        cs.sort(key=lambda c: -(c["n"] * c["R"] * (c.get("T", 1) / max(c.get("keep", 1), 1))))
        print(f"{len(cs)} configurations, {a.workers} workers", flush=True)
        import multiprocessing as mp
        t0 = time.time(); done = 0
        with mp.Pool(a.workers) as pool:
            for name, dt in pool.imap_unordered(_run, [(c, a.out) for c in cs]):
                done += 1
                if dt > 0:
                    print(f"[{done}/{len(cs)}] {name}  {dt:.0f}s  (elapsed {time.time() - t0:.0f}s)", flush=True)
    rows = summarize(a.out)
    print(f"summary: {len(rows)} rows -> {os.path.join(a.out, 'summary.json')}")
