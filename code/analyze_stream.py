"""
Tables from the stream_stats.py runs (results/stream/<model>/<dataset>/). Safe to rerun while runs arrive.

    python analyze_stream.py --runs ../results/stream --out ../results/analysis

Writes (CSV, one row per model x dataset x source x layer group unless noted):
  runs.csv         size of each run, timing, throughput
  source.csv       variance, skewness, kurtosis, autocorrelation, design effect, entropy deficit J by estimator,
                   with delete-one-document-group jackknife standard errors for the median and mean J
  convergence.csv  median and mean J at every snapshot of the sequence count, per estimator
  bounds.csv       per format: share of channels whose rate is below the Shannon lower bound, between the bounds, above
                   the Gaussian upper bound (scalar, memoryless benchmarks), and against the 32-token Gaussian block benchmark
  cross.csv        cross-channel structure per layer
  per_channel/<model>__<dataset>.npz   the per-channel arrays behind the tables

Definitions. Channel = (layer, kv head, dim). J = h(Gaussian of equal variance) - h(X) in bits, estimated on the
bounded sample of the last snapshot: J = (reference - H) / ln 2 with the reference the same estimator on standard
normal samples of the same size. Layer groups: "first" = layer 1, "deeper" = all others. Channels whose sample has
fewer than 90% distinct values are counted separately (atomic) and left out of the J summaries; float32 rounding alone
leaves more than 99% distinct at these sample sizes. The nearest-neighbour estimate is only meaningful where no value
repeats five times; position 0 repeats across sequences, so use its excl0 variant.
Scalar benchmarks at the measured distortion D of a channel: R_G = 0.5 log2(var / D); lower bound max(R_G - max(J,0), 0).
Block benchmark: reverse water-filling on the eigenvalues of the covariance of 32 consecutive tokens of the channel
(a Gaussian source with that covariance; it accounts for memory inside a block only).
"""
import argparse, csv, glob, json, math, os, sys
import numpy as np

LN2 = math.log(2.0)
EST = (("vasicek", "Hv"), ("ebrahimi", "He"), ("hist", "Hh"), ("knn4", "Hk"))


def central(pw, n):
    m1 = pw[0] / n
    m2 = pw[1] / n - m1 ** 2
    m3 = pw[2] / n - 3 * m1 * pw[1] / n + 2 * m1 ** 3
    m4 = pw[3] / n - 4 * m1 * pw[2] / n + 6 * m1 ** 2 * pw[1] / n - 3 * m1 ** 4
    m2c = np.maximum(m2, 1e-300)
    return m1, m2, m3 / m2c ** 1.5, m4 / m2c ** 2 - 3


def rwf_rate(eig, D):
    """eig [n, B] >= 0, D [n] -> rate per sample (bits) of the Gaussian block source at mean distortion D."""
    lam = np.maximum(eig.astype(np.float64), 1e-300)
    lo = np.zeros(len(D)); hi = lam.max(1)
    for _ in range(70):
        th = 0.5 * (lo + hi)
        big = np.minimum(lam, th[:, None]).mean(1) > D
        hi = np.where(big, th, hi); lo = np.where(big, lo, th)
    th = np.maximum(0.5 * (lo + hi), 1e-300)
    return np.maximum(0.5 * np.log2(lam / th[:, None]), 0).mean(1)


def pct(x, ps=(5, 25, 50, 75, 95)):
    x = x[np.isfinite(x)]
    return [float(v) for v in np.percentile(x, ps)] if len(x) else [float("nan")] * len(ps)


def jack_se(rep):
    rep = np.asarray(rep, float)
    G = len(rep)
    return float(np.sqrt((G - 1) / G * ((rep - rep.mean()) ** 2).sum()))


def analyze(d, out):
    done = json.load(open(os.path.join(d, "done.json")))
    mom = np.load(os.path.join(d, "moments.npz")); ent = np.load(os.path.join(d, "entropy.npz")); q = np.load(os.path.join(d, "quant.npz"))
    cr = np.load(os.path.join(d, "cross.npz")) if os.path.exists(os.path.join(d, "cross.npz")) else None
    model, ds = os.path.basename(os.path.dirname(d)), os.path.basename(d)
    N, T, L, H, hd = done["n_seqs"], done["seq_len"], done["n_layers"], done["n_kv_heads"], done["head_dim"]
    C = H * hd; LC = L * C; n = N * T
    layer = np.arange(LC) // C
    cols = ent["cols"]; snaps = ent["snapshots"]; snap_n = ent["snap_n"]; last = len(snaps) - 1; full = int(ent["full_snapshot"])
    jk_idx = list(ent["jack_snapshots"])
    key = dict(model=model, dataset=ds)
    runs = [dict(key, hf_model=done["model"], dtype=done["dtype"], n_seqs=N, seq_len=T, n_documents=done.get("n_documents"), layers=L, kv_heads=H,
                 head_dim=hd, channels_per_source=LC, sampled_channels=len(cols), sample_n=int(snap_n[last]), tokens_per_s=done["tokens_per_s"],
                 elapsed_s=done["elapsed_s"], peak_gpu_gib=done.get("peak_gpu_gib"), forward_s=done["timing"]["forward"],
                 stats_s=done["timing"]["stats"], quant_s=done["timing"]["quant"], sample_s=done["timing"]["sample"], post_s=done["timing"]["post"])]
    src_rows, conv_rows, bnd_rows, cross_rows = [], [], [], []
    pc = dict(cols=cols, layer=layer.astype(np.int16))
    lags = done["lags"]
    for w, wname in (("K", "keys"), ("V", "values")):
        mu, var, skew, kurt = central(mom[f"{w}_pw"], n)
        mu0, var0, _, _ = central(mom[f"{w}_pw"] - mom[f"{w}_pw0"], n - N)
        var = np.maximum(var, 1e-300)
        ac = []
        for i, lag in enumerate(lags):
            nl = N * (T - lag)
            ac.append(((mom[f"{w}_ac"][i] - mu * (mom[f"{w}_ah"][i] + mom[f"{w}_at"][i]) + nl * mu * mu) / nl / var) if lag < T else np.full(LC, np.nan))
        ac = np.array(ac)
        vsm = mom[f"{w}_sm2"] / N - (mom[f"{w}_sm1"] / N) ** 2
        deff = T * vsm / var                                             # variance of a sequence mean, in units of var / T
        # jackknife over document groups for the variance
        g1, g2, gn = mom[f"{w}_g1"], mom[f"{w}_g2"], mom["gn"]
        t1, t2, tn = g1.sum(0), g2.sum(0), gn.sum()
        var_jk = np.array([(t2 - g2[g]) / (tn - gn[g]) - ((t1 - g1[g]) / (tn - gn[g])) ** 2 for g in range(len(gn)) if gn[g] > 0])
        var_se = np.sqrt((len(var_jk) - 1) / len(var_jk) * ((var_jk - var_jk.mean(0)) ** 2).sum(0)) if len(var_jk) > 1 else np.full(LC, np.nan)
        J = {nm: (ent[f"ref_{k}"][:, None] - ent[f"{w}_{k}"]) / LN2 for nm, k in EST if f"{w}_{k}" in ent.files}
        J["impl"] = (ent["ref_impl"][:, None] - ent[f"{w}_Hv"]) / LN2
        Jx = {nm: (float(ent[f"ref_{k}_excl0"]) - ent[f"{w}_{k}_excl0"]) / LN2 for nm, k in EST if f"{w}_{k}_excl0" in ent.files and f"ref_{k}_excl0" in ent.files}
        distinct = ent[f"{w}_distinct"]
        atomic = distinct[last] < 0.9
        pc.update({f"{w}_mean": (mom[f"{w}_ref"] + mu).astype(np.float32), f"{w}_var": var.astype(np.float32), f"{w}_var_se": var_se.astype(np.float32),
                   f"{w}_var_excl0": var0.astype(np.float32), f"{w}_skew": skew.astype(np.float32), f"{w}_kurt": kurt.astype(np.float32),
                   f"{w}_ac": ac.astype(np.float32), f"{w}_deff": deff.astype(np.float32), f"{w}_distinct": distinct[last].astype(np.float32),
                   f"{w}_blk_eig": mom[f"{w}_blk_eig"].astype(np.float32)})
        for nm, v in J.items():
            pc[f"{w}_J_{nm}"] = v.astype(np.float32)                      # [snapshots, sampled channels]
        for nm, v in Jx.items():
            pc[f"{w}_Jexcl0_{nm}"] = v.astype(np.float32)
        lay_s = layer[cols]
        for grp, sel_all, sel_s in (("first", layer == 0, lay_s == 0), ("deeper", layer > 0, lay_s > 0), ("all", layer >= 0, lay_s >= 0)):
            ok = sel_s & ~atomic
            r = dict(key, source=wname, group=grp, channels=int(sel_all.sum()), sampled=int(sel_s.sum()), atomic_sampled=int((sel_s & atomic).sum()),
                     n_per_channel=n, sample_n=int(snap_n[last]))
            for nm, arr in (("var", var), ("skew", skew), ("kurt", kurt), ("deff", deff)):
                p = pct(arr[sel_all]); r.update({f"{nm}_p5": p[0], f"{nm}_p50": p[2], f"{nm}_p95": p[4]})
            r["var_rel_se_p50"] = float(np.nanmedian((var_se / var)[sel_all]))
            r["var_ratio_excl0_p50"] = float(np.nanmedian((var0 / var)[sel_all])); r["var_ratio_excl0_p5"] = float(np.nanpercentile((var0 / var)[sel_all], 5))
            for i, lag in enumerate(lags):
                if lag in (1, 8, 32, 128):
                    p = pct(ac[i][sel_all]); r.update({f"ac{lag}_p5": p[0], f"ac{lag}_p50": p[2], f"ac{lag}_p95": p[4]})
            for nm, v in J.items():
                x = v[last][ok]
                if len(x) == 0:
                    continue
                p = pct(x)
                r.update({f"J_{nm}_p5": p[0], f"J_{nm}_p25": p[1], f"J_{nm}_p50": p[2], f"J_{nm}_p75": p[3], f"J_{nm}_p95": p[4], f"J_{nm}_mean": float(x.mean()),
                          f"J_{nm}_frac_gt_0p05": float((x > 0.05).mean()), f"J_{nm}_frac_gt_0p1": float((x > 0.1).mean()), f"J_{nm}_frac_neg": float((x < 0).mean())})
            if last in jk_idx and ok.any():
                rep = -ent[f"{w}_Hv_jack"][jk_idx.index(last)][:, ok] / LN2
                rep = rep[np.abs(rep).sum(1) > 0]
                if len(rep) > 1:
                    r["J_vasicek_p50_se"] = jack_se(np.median(rep, 1)); r["J_vasicek_mean_se"] = jack_se(rep.mean(1))
                    se_c = np.sqrt((len(rep) - 1) / len(rep) * ((rep - rep.mean(0)) ** 2).sum(0))
                    r["J_vasicek_channel_se_p50"] = float(np.median(se_c))
                    if grp == "all":
                        tmp = np.full(len(cols), np.nan, np.float32); tmp[ok] = se_c; pc[f"{w}_J_vasicek_se"] = tmp
            okf = sel_s & (distinct[full] >= 0.9)
            for nm, v in Jx.items():
                if okf.any():
                    r[f"J_{nm}_full_p50"] = float(np.median(J[nm][full][okf])); r[f"J_{nm}_full_excl0_p50"] = float(np.median(v[okf]))
                    r[f"J_{nm}_full_excl0_mean"] = float(np.mean(v[okf])); r[f"J_{nm}_full_mean"] = float(np.mean(J[nm][full][okf]))
            src_rows.append(r)
            for i, S in enumerate(snaps):
                oki = sel_s & (distinct[i] >= 0.9)
                for nm, v in J.items():
                    x = v[i][oki]
                    if len(x):
                        c = dict(key, source=wname, group=grp, n_seqs=int(S), sample_n=int(snap_n[i]), positions_per_seq=int(snap_n[i] // S), estimator=nm,
                                 J_p50=float(np.median(x)), J_mean=float(x.mean()), J_p5=float(np.percentile(x, 5)), J_p95=float(np.percentile(x, 95)), channels=int(len(x)))
                        if nm == "vasicek" and i in jk_idx:
                            rep = -ent[f"{w}_Hv_jack"][jk_idx.index(i)][:, oki] / LN2
                            rep = rep[np.abs(rep).sum(1) > 0]
                            if len(rep) > 1:
                                c["J_p50_se"] = jack_se(np.median(rep, 1)); c["J_mean_se"] = jack_se(rep.mean(1))
                        conv_rows.append(c)
        # ---- formats against the benchmarks, on the sampled channels
        Jc = np.maximum(np.nan_to_num(J["vasicek"][last], nan=0.0), 0)
        var_s = var[cols]; eig_s = mom[f"{w}_blk_eig"][cols]
        for f in done["formats_run"]:
            if f"{w}|{f}|D" not in q.files:
                continue
            D = q[f"{w}|{f}|D"]; Dc = D[cols]
            stored, payload = [float(x) for x in q[f"{w}|{f}|bits"]]
            Hc = q[f"{w}|{f}|H"][cols] if f"{w}|{f}|H" in q.files else None
            valid = (Dc > 0) & (Dc < var_s) & ~atomic
            rg = np.where(valid, 0.5 * np.log2(var_s / np.where(Dc > 0, Dc, 1.0)), 0.0)
            slb = np.maximum(rg - Jc, 0)
            rb = rwf_rate(eig_s, np.where(Dc > 0, Dc, 1e-300)); rb = np.where(valid, rb, 0.0)
            pc[f"{w}|{f}|D"] = D.astype(np.float32)
            if f"{w}|{f}|H" in q.files:
                pc[f"{w}|{f}|H"] = q[f"{w}|{f}|H"].astype(np.float32)
            pc[f"{w}|{f}|Rblk"] = rb.astype(np.float32)
            for grp, sel_all, sel_s in (("first", layer == 0, lay_s == 0), ("deeper", layer > 0, lay_s > 0)):
                ok = sel_s & valid
                k = max(int(ok.sum()), 1)
                r = dict(key, source=wname, group=grp, format=f, stored_bits=stored, payload_bits=payload, metadata_bits=stored - payload,
                         channels=int(sel_s.sum()), pct_no_benchmark=100.0 * float((sel_s & ~valid).sum()) / max(int(sel_s.sum()), 1),
                         nmse_pooled=float(D[sel_all].sum() / var[sel_all].sum()), gauss_rate_mean=float(rg[ok].mean()) if ok.any() else float("nan"),
                         slb_rate_mean=float(slb[ok].mean()) if ok.any() else float("nan"), block_rate_mean=float(rb[ok].mean()) if ok.any() else float("nan"))
                for tag, rate in (("stored", np.full(len(cols), stored)), ("entropy_meta", None if Hc is None else Hc + (stored - payload))):
                    if rate is None:
                        continue
                    below, above = (rate < slb) & ok, (rate > rg) & ok
                    r.update({f"{tag}_pct_below": 100.0 * below.sum() / k, f"{tag}_pct_between": 100.0 * (ok & ~below & ~above).sum() / k,
                              f"{tag}_pct_above": 100.0 * above.sum() / k, f"{tag}_pct_below_block": 100.0 * ((rate < rb) & ok).sum() / k,
                              f"{tag}_pct_below_slb_but_above_block": 100.0 * (below & (rate >= rb)).sum() / k,
                              f"{tag}_margin_over_gauss_p50": float(np.median((rate - rg)[ok])) if ok.any() else float("nan"),
                              f"{tag}_margin_over_block_p50": float(np.median((rate - rb)[ok])) if ok.any() else float("nan")})
                    if tag == "stored" and below.any():
                        r["below_ac1_p50"] = float(np.nanmedian(ac[0][cols][below])); r["rest_ac1_p50"] = float(np.nanmedian(ac[0][cols][ok & ~below]))
                        for lag_ in (8, 32, 128):
                            if lag_ in lags:
                                li = lags.index(lag_)
                                r[f"below_ac{lag_}_p50"] = float(np.nanmedian(ac[li][cols][below])); r[f"rest_ac{lag_}_p50"] = float(np.nanmedian(ac[li][cols][ok & ~below]))
                        r["below_deff_p50"] = float(np.nanmedian(deff[cols][below])); r["rest_deff_p50"] = float(np.nanmedian(deff[cols][ok & ~below]))
                        r["below_J_p50"] = float(np.median(Jc[below])); r["rest_J_p50"] = float(np.median(Jc[ok & ~below]))
                if Hc is not None:
                    r["code_entropy_mean"] = float(np.nanmean(Hc[sel_s]))
                bnd_rows.append(r)
        if cr is not None and f"{w}_eig_cov" in cr.files:
            ev = cr[f"{w}_eig_cov"].astype(np.float64)
            for l in range(L):
                e = np.maximum(ev[l], 1e-300); pr = e / e.sum()
                cross_rows.append(dict(key, source=wname, layer=l + 1, klt_gain_head_heldout_bits=float(np.mean(cr[f"{w}_klt_gain_head_heldout"][l])),
                                       klt_gain_head_insample_bits=float(np.mean(cr[f"{w}_klt_gain_head_insample"][l])),
                                       klt_gain_layer_heldout_bits=float(cr[f"{w}_klt_gain_layer_heldout"][l]),
                                       abs_corr_within_head=float(cr[f"{w}_abs_corr_within_head"][l]), abs_corr_across_heads=float(cr[f"{w}_abs_corr_across_heads"][l]),
                                       participation_ratio=float(1.0 / (pr ** 2).sum()), channels=C,
                                       alloc_gain_bits=float(0.5 * np.log2(var[layer == l].mean() / np.exp(np.log(var[layer == l]).mean())))))
    os.makedirs(os.path.join(out, "per_channel"), exist_ok=True)
    np.savez_compressed(os.path.join(out, "per_channel", f"{model}__{ds}.npz"), **pc)
    return runs, src_rows, conv_rows, bnd_rows, cross_rows


def write_csv(path, rows):
    if not rows:
        return
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path + ".tmp", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader(); w.writerows(rows)
    os.replace(path + ".tmp", path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", default=None)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    cache = os.path.join(a.out, "_cache")
    os.makedirs(cache, exist_ok=True)
    allr = [[], [], [], [], []]
    dirs = sorted(os.path.dirname(p) for p in glob.glob(os.path.join(a.runs, "*", "*", "done.json")))
    for d in dirs:
        if a.only and a.only not in d:
            continue
        tag = os.path.basename(os.path.dirname(d)) + "__" + os.path.basename(d)
        cp = os.path.join(cache, tag + ".json")
        if os.path.exists(cp) and os.path.getmtime(cp) > os.path.getmtime(os.path.join(d, "done.json")) and os.path.getmtime(cp) > os.path.getmtime(os.path.abspath(__file__)):
            res = json.load(open(cp))
        else:
            try:
                res = analyze(d, a.out)
            except Exception as e:
                print(f"!!! {tag}: {type(e).__name__}: {e}", flush=True)
                continue
            json.dump(res, open(cp, "w"))
            print("analyzed", tag, flush=True)
        for i in range(5):
            allr[i].extend(res[i])
    for name, rows in zip(("runs", "source", "convergence", "bounds", "cross"), allr):
        write_csv(os.path.join(a.out, name + ".csv"), rows)
    print(f"{len(allr[0])} runs -> {a.out}")
