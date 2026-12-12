"""
Tables from the pred_stream.py runs (results/pred/<model>/<tag>/). Safe to rerun while runs arrive.

    python analyze_pred.py --runs ../results/pred --out ../results/analysis_pred

  oneshot.csv    per model x run x cut x format: mean KL (bits) with a 95% bootstrap interval over sequences, median,
                 95th and 99th percentile, mean total variation, top-1 agreement, change of the log2 likelihood of the
                 real next token (and the perplexity ratio), relative squared error of keys and values
  slopes.csv     slope of log2(mean KL) and log2(mean TV) against the payload bits b of int:b:32, fitted over b = 4..8 and
                 b = 1..8, and every one-bit step, each with a bootstrap interval; predicted -2 (KL) and -1 (TV)
  context.csv    slope of log2(mean KL) against log2(context length), per format
  keys_values.csv  KL with only the keys compressed over KL with only the values compressed; sum against both
  kept.csv       cache kept compressed at every position (teacher forced) against compressed once, same sequences
  gen.csv        greedy continuation with the cache kept compressed against the exact cache: token agreement
  precision.csv  the exact-cache decode step of the model in another floating-point type against float32
Intervals resample sequences (one document each for fineweb_edu; several windows per document for wikitext2 and pg19,
where the interval is therefore too narrow).
"""
import argparse, csv, glob, json, os
import numpy as np

RNG = np.random.default_rng(0)
NB = 1000


def boot_w(n):
    return RNG.multinomial(n, np.full(n, 1.0 / n), size=NB) / n          # [NB, n] weights


def ci(reps):
    lo, hi = np.percentile(reps, [2.5, 97.5], axis=0)
    return lo, hi


def fit_slope(x, Y):
    """least-squares slope of the columns of Y [..., len(x)] against x"""
    x = np.asarray(x, float); xc = x - x.mean()
    return (Y * xc).sum(-1) / (xc ** 2).sum()


def write_csv(path, rows):
    if not rows:
        return
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path + ".tmp", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
    os.replace(path + ".tmp", path)


def analyze(d, curves):
    meta = json.load(open(os.path.join(d, "meta.json")))
    model, tag = os.path.basename(os.path.dirname(d)), os.path.basename(d)
    key = dict(model=model, run=tag, dataset=meta["dataset"], dtype=meta["dtype"])
    o = np.load(os.path.join(d, "oneshot.npz"))
    cuts, cfgs = [int(c) for c in o["cuts"]], [str(c) for c in o["configs"]]
    kl, tv, top1 = o["one_kl"], o["one_tv"], o["one_top1"]
    dn = o["one_nll_q"] - o["ref_nll_p"][:, :, None]
    N = kl.shape[0]
    W = boot_w(N)
    bm = lambda X: np.tensordot(W, X, axes=(1, 0))                        # bootstrap means [NB, ...]
    klm, tvm, t1m, dnm = kl.mean(0), tv.mean(0), top1.mean(0), dn.mean(0)
    klb, tvb, t1b, dnb = bm(kl), bm(tv), bm(top1), bm(dn)
    one, slopes, ctx, kv, kept, gen, prec = [], [], [], [], [], [], []
    for qi, cut in enumerate(cuts):
        for j, c in enumerate(cfgs):
            l1, h1 = ci(klb[:, qi, j]); l2, h2 = ci(tvb[:, qi, j]); l3, h3 = ci(t1b[:, qi, j]); l4, h4 = ci(dnb[:, qi, j])
            one.append(dict(key, cut=cut, config=c, n=N, bits_k=float(o["bits_kv"][j, 0]), bits_v=float(o["bits_kv"][j, 1]),
                            kl_mean=klm[qi, j], kl_lo=l1, kl_hi=h1, kl_median=float(np.median(kl[:, qi, j])),
                            kl_p95=float(np.percentile(kl[:, qi, j], 95)), kl_p99=float(np.percentile(kl[:, qi, j], 99)),
                            tv_mean=tvm[qi, j], tv_lo=l2, tv_hi=h2, tv_median=float(np.median(tv[:, qi, j])), tv_p95=float(np.percentile(tv[:, qi, j], 95)),
                            top1=t1m[qi, j], top1_lo=l3, top1_hi=h3, dnll_bits=dnm[qi, j], dnll_lo=l4, dnll_hi=h4, ppl_ratio=float(2 ** dnm[qi, j]),
                            nll_ref_bits=float(o["ref_nll_p"][:, qi].mean()), H_ref_bits=float(o["ref_H_p"][:, qi].mean()),
                            nmse_k=float((o["one_mse_k"][:, qi, j] / o["ref_var_k"][:, qi]).mean()), nmse_v=float((o["one_mse_v"][:, qi, j] / o["ref_var_v"][:, qi]).mean()),
                            pinsker_ratio=float(tvm[qi, j] / np.sqrt(max(klm[qi, j], 1e-300) * np.log(2) / 2))))
        # precision scaling of int:b:32
        bs = [b for b in range(1, 9) if f"int:{b}:32" in cfgs]
        idx = [cfgs.index(f"int:{b}:32") for b in bs]
        for name, M, B_, pred in (("kl", klm, klb, -2.0), ("tv", tvm, tvb, -1.0)):
            for lo_b, hi_b in ((4, 8), (1, 8), (6, 8), (1, 4)):
                sel = [i for i, b in enumerate(bs) if lo_b <= b <= hi_b]
                if len(sel) < 2:
                    continue
                xb = [bs[i] for i in sel]; ii = [idx[i] for i in sel]
                s = float(fit_slope(xb, np.log2(np.maximum(M[qi, ii], 1e-300))))
                sl, sh = ci(fit_slope(xb, np.log2(np.maximum(B_[:, qi, ii], 1e-300))))
                slopes.append(dict(key, cut=cut, metric=name, bits_from=lo_b, bits_to=hi_b, slope=s, lo=float(sl), hi=float(sh), predicted=pred,
                                   predicted_in_interval=bool(sl <= pred <= sh)))
            for i in range(len(bs) - 1):
                if bs[i + 1] == bs[i] + 1:
                    r = np.log2(np.maximum(B_[:, qi, idx[i + 1]], 1e-300) / np.maximum(B_[:, qi, idx[i]], 1e-300))
                    sl, sh = ci(r)
                    slopes.append(dict(key, cut=cut, metric=name, bits_from=bs[i], bits_to=bs[i + 1], slope=float(np.log2(M[qi, idx[i + 1]] / M[qi, idx[i]])),
                                       lo=float(sl), hi=float(sh), predicted=pred, predicted_in_interval=bool(sl <= pred <= sh)))
        for b in (2, 4, 6, 8):
            names = (f"int:{b}:32@k", f"int:{b}:32@v", f"int:{b}:32")
            if all(n_ in cfgs for n_ in names):
                k_, v_, a_ = (cfgs.index(n_) for n_ in names)
                r = klb[:, qi, k_] / np.maximum(klb[:, qi, v_], 1e-300); sl, sh = ci(r)
                kv.append(dict(key, cut=cut, bits=b, kl_keys=klm[qi, k_], kl_values=klm[qi, v_], kl_both=klm[qi, a_], keys_over_values=klm[qi, k_] / klm[qi, v_],
                               lo=float(sl), hi=float(sh), both_over_sum=klm[qi, a_] / (klm[qi, k_] + klm[qi, v_])))
    if len(cuts) >= 3:
        for j, c in enumerate(cfgs):
            x = np.log2(cuts)
            for name, M, B_ in (("kl", klm, klb), ("tv", tvm, tvb)):
                s = float(fit_slope(x, np.log2(np.maximum(M[:, j], 1e-300))))
                sl, sh = ci(fit_slope(x, np.log2(np.maximum(B_[:, :, j], 1e-300))))
                ctx.append(dict(key, config=c, metric=name, cut_from=cuts[0], cut_to=cuts[-1], loglog_slope=s, lo=float(sl), hi=float(sh),
                                zero_in_interval=bool(sl <= 0 <= sh), first=M[0, j], last=M[-1, j]))
    kp = os.path.join(d, "kept.npz")
    if os.path.exists(kp):
        k = np.load(kp)
        kk = k["kept_kl"].astype(np.float64)                             # [n, formats, T-1]
        n_k, T1 = kk.shape[0], kk.shape[2]
        Wk = boot_w(n_k)
        cum = kk.cumsum(2)
        for j, c in enumerate(k["kept"]):
            c = str(c)
            curves[f"{model}|{tag}|{c}|kl_by_position"] = kk[:, j].mean(0).astype(np.float32)
            curves[f"{model}|{tag}|{c}|tv_by_position"] = k["kept_tv"][:, j].mean(0).astype(np.float32)
            row = dict(key, format=c, n=n_k, stored_bits=float(k["kept_bits"][j]), kl_mean_all_positions=float(kk[:, j].mean()),
                       tv_mean_all_positions=float(k["kept_tv"][:, j].mean()), top1_all_positions=float(k["kept_top1"][:, j].mean()),
                       dnll_bits_all_positions=float((k["kept_nll_q"][:, j] - k["kept_nll_p"]).mean()))
            row["ppl_ratio"] = float(2 ** row["dnll_bits_all_positions"])
            for qi, cut in enumerate(cuts):
                if cut >= T1:
                    continue
                kc = kk[:, j, cut]; lo_, hi_ = ci(Wk @ kc)
                row[f"kept_kl_at_{cut}"] = float(kc.mean()); row[f"kept_kl_at_{cut}_lo"] = float(lo_); row[f"kept_kl_at_{cut}_hi"] = float(hi_)
                row[f"kept_cum_kl_to_{cut}"] = float(cum[:, j, cut - 1].mean())
                if c in cfgs:
                    oc = kl[:n_k, qi, cfgs.index(c)]
                    r = (Wk @ kc) / np.maximum(Wk @ oc, 1e-300); lo_, hi_ = ci(r)
                    row[f"once_kl_at_{cut}"] = float(oc.mean()); row[f"kept_over_once_at_{cut}"] = float(kc.mean() / oc.mean())
                    row[f"kept_over_once_at_{cut}_lo"] = float(lo_); row[f"kept_over_once_at_{cut}_hi"] = float(hi_)
            kept.append(row)
    gp = os.path.join(d, "gen.npz")
    if os.path.exists(gp):
        g = np.load(gp)
        ex, kq = g["gen_exact"], g["gen_kept"]                            # [n, G], [n, formats, G]
        for j, c in enumerate(g["kept"]):
            same = kq[:, j] == ex
            first = np.where(same.all(1), same.shape[1], (~same).argmax(1))
            gen.append(dict(key, format=str(c), n=int(ex.shape[0]), steps=int(ex.shape[1]), token_agreement=float(same.mean()),
                            sequences_identical=float(same.all(1).mean()), first_divergence_median=float(np.median(first)),
                            identical_after_16=float((first >= 16).mean()), identical_after_64=float((first >= 64).mean())))
            curves[f"{model}|{tag}|{c}|gen_survival"] = np.array([(first >= t).mean() for t in range(ex.shape[1] + 1)], np.float32)
    pp = os.path.join(d, "precision.npz")
    if os.path.exists(pp):
        p = np.load(pp)
        for dt in p["dtypes"]:
            dt = str(dt)
            for qi, cut in enumerate(cuts):
                x = p[f"prec_{dt}_kl"][:, qi]; lo_, hi_ = ci(boot_w(len(x)) @ x)
                prec.append(dict(key, other_dtype=dt, cut=cut, n=int(len(x)), kl_mean=float(x.mean()), kl_lo=float(lo_), kl_hi=float(hi_), kl_median=float(np.median(x)),
                                 tv_mean=float(p[f"prec_{dt}_tv"][:, qi].mean()), top1=float(p[f"prec_{dt}_top1"][:, qi].mean()),
                                 dnll_bits=float((p[f"prec_{dt}_nll_q"][:, qi] - o["ref_nll_p"][:, qi]).mean())))
    return one, slopes, ctx, kv, kept, gen, prec


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    allr = [[] for _ in range(7)]
    curves = {}
    for d in sorted(os.path.dirname(p) for p in glob.glob(os.path.join(a.runs, "*", "*", "meta.json"))):
        try:
            res = analyze(d, curves)
        except Exception as e:
            print(f"!!! {d}: {type(e).__name__}: {e}", flush=True)
            continue
        for i in range(7):
            allr[i].extend(res[i])
    for name, rows in zip(("oneshot", "slopes", "context", "keys_values", "kept", "gen", "precision"), allr):
        write_csv(os.path.join(a.out, name + ".csv"), rows)
    np.savez_compressed(os.path.join(a.out, "curves.npz"), **curves)
    print(f"{len(set((r['model'], r['run']) for r in allr[0]))} runs -> {a.out}")
