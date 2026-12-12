"""
Analysis of the finished estimator validation (code/estimator_validation.py): tables, figures, LaTeX macros.

Reads   summary.csv and raw/<config>.npz in this directory (nothing is simulated here).
Writes  tables/*.csv, figures/*.pdf + *.png, numbers.tex, tables/report_numbers.txt (plain dump used for the report).

  OMP_NUM_THREADS=2 ../../.venv/bin/python analyze.py

Conventions
  J in bits. "raw": reference = exact Gaussian entropy. "cal": minus the mean raw estimate on the i.i.d. Gaussian
  configuration of the same n. "impl" exists only as raw (it carries its own 8-column Gaussian reference).
  se_bias: Monte Carlo standard error of the bias. For raw rows it is se_mean. For cal rows the calibration constant is
  itself a Monte Carlo mean from the independent i.i.d. Gaussian configuration, so its standard error is added in
  quadrature. For the i.i.d. Gaussian configuration itself the cal bias is zero by construction (se_bias empty).
"""
import json, math, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy import stats as _st

HERE = os.path.dirname(os.path.abspath(__file__))
TAB, FIG, RAW = (os.path.join(HERE, d) for d in ("tables", "figures", "raw"))
os.makedirs(TAB, exist_ok=True); os.makedirs(FIG, exist_ok=True)

SMALL = ["t30", "gg1.7", "t15", "gg2.5", "t10", "mix1.0", "gg1.5", "gg3.0"]        # true J 0.001-0.02 bit
N_MAIN, N_BIG = 12288, 131072


# ---------------------------------------------------------------------------------------------------- load
d = pd.read_csv(os.path.join(HERE, "summary.csv"))
d["dither"] = d["dither"].map(lambda v: {"True": 1, "False": 0}.get(str(v), np.nan))
d["source"] = np.where(d.kind == "iid", d.config.str.replace(r"^iid_", "", regex=True).str.replace(r"_n\d+$", "", regex=True), d.dist)
for c in ("S", "T", "keep"):
    d[c] = d[c].astype("Int64")
d["layout"] = np.where(d.S.notna(), d.S.astype(str) + "x" + d["T"].astype(str) + "_keep" + d.keep.astype(str), "")

g = d[(d.kind == "iid") & (d.dist == "gauss") & (d.variant == "raw")].set_index(["n", "estimator"])
se_cal = g.se_mean.to_dict()                                                  # (n, estimator) -> SE of the calibration constant


def _se_bias(r):
    if r.variant == "raw":
        return r.se_mean
    if r.kind == "iid" and r.dist == "gauss":
        return np.nan                                                         # zero by construction
    return math.hypot(r.se_mean, se_cal[(r.n, r.estimator)])


d["se_bias"] = d.apply(_se_bias, axis=1)
d["bias_over_se"] = d.bias / d.se_bias
d["bias_within_2se"] = np.where(d.se_bias.isna(), "by construction", np.where(d.bias.abs() <= 2 * d.se_bias, "yes", "no"))
d["ev"] = d.estimator + "_" + d.variant


def save(df, name, **kw):
    df.to_csv(os.path.join(TAB, name), index=kw.pop("index", False), float_format="%.6g", **kw)
    print(f"wrote tables/{name}  ({len(df)} rows)")


def row(config, est, variant="raw"):
    r = d[(d.config == config) & (d.estimator == est) & (d.variant == variant)]
    assert len(r) == 1, (config, est, variant, len(r))
    return r.iloc[0]


def raw(config):
    z = np.load(os.path.join(RAW, config + ".npz"))
    return {k: z[k] for k in z.files if k not in ("config", "J_true")}


# ---------------------------------------------------------------------------------------------------- consistency checks
# impl differs from raw Vasicek by a constant per n; calibrated Ebrahimi is identical to calibrated Vasicek.
for cfg in d.config.unique():
    z = raw(cfg)
    assert np.ptp(z["impl"] - z["vasicek"]) < 1e-9, cfg
    assert all(np.isfinite(v).all() for v in z.values()), cfg
m_ = d[d.variant == "cal"].pivot_table(index="config", columns="estimator", values="bias")
EBR_MAXDIFF = float((m_.ebrahimi - m_.vasicek).abs().max())
assert EBR_MAXDIFF < 1e-9


# ---------------------------------------------------------------------------------------------------- (a) i.i.d.
iid = d[d.kind == "iid"].sort_values(["J_true", "source", "n", "estimator", "variant"])
save(iid[["source", "J_true", "n", "R", "estimator", "variant", "mean", "bias", "se_bias", "bias_within_2se", "sd", "rmse"]],
     "iid_bias_sd_rmse.csv")
shown = ["impl_raw", "vasicek_raw", "vasicek_halfm_cal", "vasicek_2m_cal", "knn4_raw", "knn4_cal", "kde_raw", "kde_cal", "hist_raw", "hist_cal"]
w = iid.pivot_table(index=["source", "J_true", "n"], columns="ev", values=["bias", "sd", "rmse"])
w = w.reindex(columns=[(q, e) for q in ("bias", "sd", "rmse") for e in shown]).sort_index(level=["J_true", "n"])
w.columns = [f"{q}_{e}" for q, e in w.columns]
save(w.reset_index().sort_values(["J_true", "n"]), "iid_wide_selected.csv")

# sd scaling with n: least-squares slope of log sd against log n over the six n.
# SE of the slope from var(log sd) ~ 1/(2(R-1)) (normal approximation; unreliable for heavy tails such as t3).
rows = []
for (src, est), s in iid[iid.variant == "raw"].groupby(["source", "estimator"]):
    s = s.sort_values("n"); x = np.log(s.n.values.astype(float)); y = np.log(s.sd.values)
    xc = x - x.mean(); slope = float((xc * y).sum() / (xc ** 2).sum())
    se = float(math.sqrt((xc ** 2 / (2 * (s.R.values - 1))).sum()) / (xc ** 2).sum())
    rows.append(dict(source=src, J_true=s.J_true.iloc[0], estimator=est, slope_loglog=slope, slope_se_approx=se,
                     **{f"sd_n{n}": float(v) for n, v in zip(s.n, s.sd)}))
sdsc = pd.DataFrame(rows).sort_values(["J_true", "estimator"])
save(sdsc, "sd_scaling.csv")


# ---------------------------------------------------------------------------------------------------- (b) AR(1)
ar = d[d.kind == "ar1"].sort_values(["dist", "n", "S", "keep", "rho", "estimator", "variant"])
save(ar.rename(columns={"dist": "marginal"})[["marginal", "J_true", "layout", "S", "T", "keep", "n", "R", "rho", "estimator", "variant",
                                               "mean", "bias", "se_bias", "bias_within_2se", "sd"]], "ar1_bias_sd.csv")
w = ar[ar.ev.isin(["impl_raw", "knn4_cal", "kde_cal", "hist_cal", "vasicek_halfm_cal"])].pivot_table(
    index=["dist", "layout", "n", "rho"], columns="ev", values=["bias", "se_bias", "sd"])
w.columns = [f"{q}_{e}" for q, e in w.columns]
save(w.reset_index().rename(columns={"dist": "marginal"}), "ar1_wide_selected.csv")

# ---------------------------------------------------------------------------------------------------- (c) offsets
of = d[d.kind == "offset"].sort_values(["n", "S", "icc", "estimator", "variant"])
save(of[["layout", "S", "T", "keep", "n", "R", "icc", "estimator", "variant", "J_true", "mean", "bias", "se_bias", "bias_within_2se", "sd"]],
     "offset_bias_sd.csv")

# ---------------------------------------------------------------------------------------------------- (d) rounding
ro = d[d.kind == "round"].copy()
ro["format"] = ro["mode"].str.replace("grid:", "grid ", regex=False)
ro = ro.sort_values(["n", "mu", "format", "dither", "estimator", "variant"])
save(ro.rename(columns={"mu": "mean_in_sd", "distinct": "distinct_fraction", "mean": "mean_estimate", "J_true": "J_true_unrounded"})[
    ["n", "mean_in_sd", "format", "dither", "distinct_fraction", "R", "estimator", "variant", "J_true_unrounded", "mean_estimate", "se_bias", "sd"]],
    "rounding_dither.csv")
w = ro[ro.ev.isin(["impl_raw", "knn4_raw", "kde_cal", "hist_cal"])].pivot_table(
    index=["n", "mu", "format", "dither", "distinct"], columns="ev", values="mean").reset_index()
save(w.rename(columns={"mu": "mean_in_sd", "distinct": "distinct_fraction"}), "rounding_wide_selected.csv")


# ---------------------------------------------------------------------------------------------------- estimator comparison
alts = ["vasicek_halfm_cal", "vasicek_2m_cal", "knn4_raw", "knn4_cal", "kde_cal", "hist_cal"]
rows = []
for ev in ["impl_raw"] + alts:
    for n in (1536, N_MAIN, N_BIG, 204800):
        s = iid[(iid.ev == ev) & (iid.n == n) & iid.source.isin(SMALL)]
        est, var = ev.rsplit("_", 1)
        one = lambda cfg, col="bias": float(row(cfg, est, var)[col])
        r_ = dict(estimator=est, variant=var, n=n, smallJ_max_abs_bias=float(s.bias.abs().max()), smallJ_rms_bias=float(np.sqrt((s.bias ** 2).mean())),
                  smallJ_median_sd=float(s.sd.median()), smallJ_rms_rmse=float(np.sqrt((s.rmse ** 2).mean())),
                  gauss_raw_bias=float(row(f"iid_gauss_n{n}", est, "raw").bias), gauss_sd=float(row(f"iid_gauss_n{n}", est, "raw").sd),
                  uniform_bias=one(f"iid_uniform_n{n}"), laplace_bias=one(f"iid_laplace_n{n}"), t3_bias=one(f"iid_t3_n{n}"))
        if n in (N_MAIN, N_BIG):
            lay = "S48_T256_keep256" if n == N_MAIN else "S256_T512_keep512"
            r_.update(ar1_gauss_rho0p95_bias=one(f"ar1_gauss_rho0.95_{lay}"),
                      grid0p01_nodither_mean=one(f"round_grid0.01_mu0.0_dither0_n{n}", "mean"),
                      f16_nodither_mean=one(f"round_f16_mu0.0_dither0_n{n}", "mean"))
        rows.append(r_)
cmp_ = pd.DataFrame(rows)
save(cmp_, "estimator_comparison.csv")
# best alternative: smallest RMS of the RMSE over the small-J sources at n = 12288 and 131072 together
score = {ev: float(np.sqrt((iid[(iid.ev == ev) & iid.n.isin([N_MAIN, N_BIG]) & iid.source.isin(SMALL)].rmse ** 2).mean())) for ev in ["impl_raw"] + alts}
BEST = min(alts, key=score.get)
BEST_E, BEST_V = BEST.rsplit("_", 1)
print("small-J RMS RMSE (bit):", {k: round(v, 6) for k, v in sorted(score.items(), key=lambda kv: kv[1])}, "-> best alternative", BEST)

# ---------------------------------------------------------------------------------------------------- (e) resolution
res = iid[iid.source.isin(SMALL)].copy()
res["rel_bias"] = res.bias / res.J_true
res["two_sd_over_J_true"] = 2 * res.sd / res.J_true
cols = ["source", "J_true", "n", "R", "estimator", "variant", "mean", "bias", "se_bias", "bias_over_se", "bias_within_2se", "rel_bias", "sd",
        "two_sd_over_J_true", "rmse"]
main = res[res.n.isin([N_MAIN, N_BIG]) & res.ev.isin(["impl_raw", BEST])].sort_values(["n", "J_true", "estimator"])
save(main[cols], "resolution_smallJ.csv")
save(res.sort_values(["n", "J_true", "estimator", "variant"])[cols], "resolution_smallJ_all_estimators.csv")


# ---------------------------------------------------------------------------------------------------- reference offset
# The offset of the project's 8-column Gaussian reference at a given n is the mean impl estimate on Gaussian samples.
# Primary estimate: the i.i.d. Gaussian configuration. Pooled estimate: all configurations at the same n whose samples
# are i.i.d. Gaussian, exactly (AR(1) with rho = 0) or to within rounding far below the estimator's resolution
# (float32 with and without dither; float16, grid 0.003 and grid 0.01 with dither; bfloat16 at mean 0 with dither).
def gauss_equiv(n):
    fam = {"iid_gauss": [f"iid_gauss_n{n}"],
           "ar1_rho0": sorted(c for c in d.config.unique() if c.startswith("ar1_gauss_rho0.0_") and int(d[d.config == c].n.iloc[0]) == n),
           "float32": [f"round_f32_mu{mu}_dither{k}_n{n}" for mu in ("0.0", "5.0") for k in (0, 1)],
           "fine_step_dithered": [f"round_{m}_mu{mu}_dither1_n{n}" for m in ("f16", "grid0.003", "grid0.01") for mu in ("0.0", "5.0")]
                                 + [f"round_bf16_mu0.0_dither1_n{n}"]}
    have = set(d.config.unique())
    return {k: [c for c in v if c in have] for k, v in fam.items()}


rows, prow = [], []
for n in sorted(iid.n.unique()):
    r = row(f"iid_gauss_n{n}", "impl"); z = raw(f"iid_gauss_n{n}")
    fam = gauss_equiv(n)
    vals = {k: [raw(c)["impl"] for c in v] for k, v in fam.items() if v}
    allv = [x for v in vals.values() for x in v]
    p = np.concatenate(allv)
    mu_c = np.array([x.mean() for x in allv]); se_c = np.array([x.std(ddof=1) / math.sqrt(len(x)) for x in allv])
    wgt = 1 / se_c ** 2; mbar = (wgt * mu_c).sum() / wgt.sum()
    chi2 = float((wgt * (mu_c - mbar) ** 2).sum()); dof = len(allv) - 1
    pval = float(_st.chi2.sf(chi2, dof)) if dof > 0 else np.nan
    rows.append(dict(n=int(n), m=max(2, int(round(math.sqrt(n)))), R=int(r.R), offset_bits=float(r["mean"]), se=float(r.se_mean),
                     offset_over_se=float(r["mean"] / r.se_mean), sd_single_estimate=float(r.sd), sd_over_sqrt8=float(r.sd / math.sqrt(8)),
                     impl_minus_vasicek_raw=float((z["impl"] - z["vasicek"]).mean()), vasicek_raw_gauss_bias=float(row(f"iid_gauss_n{n}", "vasicek").bias),
                     pooled_configs=len(allv), pooled_R=len(p), pooled_offset_bits=float(p.mean()), pooled_se=float(p.std(ddof=1) / math.sqrt(len(p))),
                     pooled_offset_over_se=float(p.mean() / (p.std(ddof=1) / math.sqrt(len(p)))),
                     heterogeneity_chi2=chi2 if dof > 0 else np.nan, heterogeneity_dof=dof, heterogeneity_p=pval))
    for k, v in vals.items():
        q = np.concatenate(v)
        prow.append(dict(n=int(n), family=k, configs=len(v), R=len(q), mean_impl_bits=float(q.mean()), se=float(q.std(ddof=1) / math.sqrt(len(q))),
                         per_config_means_bits=" ".join(f"{x.mean():+.6f}" for x in v)))
ref = pd.DataFrame(rows)
save(ref, "reference_offset.csv")
refp = pd.DataFrame(prow)
save(refp, "reference_offset_pooled_by_family.csv")

# negative estimates and the effect of clipping at zero (impl), from the per-replicate values
rows = []
for cfg in iid.config.unique():
    v = raw(cfg)["impl"]; r = row(cfg, "impl")
    rows.append(dict(source=r.source, J_true=float(r.J_true), n=int(r.n), R=len(v), mean=float(v.mean()), median=float(np.median(v)),
                     frac_negative=float((v < 0).mean()), mean_clipped_at_0=float(np.maximum(v, 0).mean()),
                     clipping_excess=float(np.maximum(v, 0).mean() - v.mean())))
clip = pd.DataFrame(rows).sort_values(["J_true", "n"])
save(clip, "impl_negative_and_clipping.csv")


# ---------------------------------------------------------------------------------------------------- figures
INK, GRAY, GRID = "#0b0b0b", "#898781", "#e1e0d9"
STY = {  # one colour / marker / dash per estimator, in every figure
    "impl":          dict(color=INK,       marker="o", ls="-",              label="impl (project)"),
    "vasicek":       dict(color=GRAY,      marker="x", ls=(0, (1, 1)),      label="Vasicek, no reference"),
    "vasicek_halfm": dict(color=GRAY,      marker="D", ls=(0, (4, 1, 1, 1)), label="Vasicek, m/2"),
    "knn4":          dict(color="#2a78d6", marker="s", ls="--",             label="kNN, k = 4"),
    "kde":           dict(color="#eb6834", marker="^", ls="-.",             label="KDE"),
    "hist":          dict(color="#1baf7a", marker="v", ls=(0, (5, 1)),      label="histogram"),
}
plt.rcParams.update({"font.size": 7.5, "axes.labelsize": 7.5, "axes.titlesize": 7.5, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
                     "legend.fontsize": 6.5, "axes.linewidth": 0.6, "lines.linewidth": 1.0, "lines.markersize": 3.2,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5,
                     "axes.axisbelow": True, "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
                     "pdf.fonttype": 42, "ps.fonttype": 42, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                     "xtick.minor.width": 0.4, "ytick.minor.width": 0.4, "errorbar.capsize": 1.2})
W = 3.45                                                                       # single-column width, inches
MB = 1e3                                                                       # bias axes in 10^-3 bit


def savefig(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG, f"{name}.{ext}"), dpi=300)
    plt.close(fig)
    print(f"wrote figures/{name}.pdf/.png")


def eb(ax, x, y, e, est, **kw):
    s = STY[est]
    ax.errorbar(x, y, yerr=e, color=s["color"], marker=s["marker"], ls=s["ls"], elinewidth=0.6, mfc=kw.pop("mfc", s["color"]),
                mec=s["color"], mew=0.7, **kw)


def legend_handles(ests):
    return [Line2D([], [], color=STY[e]["color"], marker=STY[e]["marker"], ls=STY[e]["ls"], label=STY[e]["label"]) for e in ests]


NS = sorted(iid.n.unique())
NTICKS = [1536, 12288, 131072]
NLAB = ["1,536", "12,288", "131,072"]

# (i) bias against n
panels = [("gauss", "raw"), ("t10", "cal"), ("gg3.0", "cal"), ("mix1.0", "cal"), ("laplace", "cal")]
names = {"gauss": "Gaussian", "t10": "Student t, 10 d.o.f.", "gg3.0": r"gen. Gaussian, $\beta$ = 3", "mix1.0": "mixture, separation 1", "laplace": "Laplace"}
fig, axs = plt.subplots(3, 2, figsize=(W, 4.9))
for ax, (src, var) in zip(axs.flat, panels):
    ests = ["impl", "vasicek", "knn4", "kde", "hist"] if var == "raw" else ["impl", "vasicek_halfm", "knn4", "kde", "hist"]
    for j, e in enumerate(ests):
        s = iid[(iid.source == src) & (iid.estimator == e) & (iid.variant == ("raw" if e == "impl" else var))].sort_values("n")
        se = s.se_bias.fillna(s.se_mean)
        eb(ax, s.n * (1 + 0.05 * (j - 2)), MB * s.bias, 2 * MB * se, e)
    ax.axhline(0, color=INK, lw=0.5)
    ax.set_xscale("log"); ax.set_xticks(NTICKS); ax.set_xticklabels(NLAB); ax.minorticks_off()
    jt = float(iid[iid.source == src].J_true.iloc[0])
    ax.set_title(f"{names[src]}\ntrue J = {MB * jt:.1f}, calibrated" if jt else f"{names[src]}\ntrue J = 0, no calibration", fontsize=6.8, pad=3)
for ax in axs[:, 0]:
    ax.set_ylabel(r"bias (10$^{-3}$ bit)")
for ax in (axs[2, 0], axs[1, 1]):
    ax.set_xlabel("samples per channel, n")
axs[2, 1].axis("off")
axs[2, 1].legend(handles=legend_handles(["impl", "vasicek", "vasicek_halfm", "knn4", "kde", "hist"]), loc="center", frameon=False,
                 title="bars: $\\pm$2 Monte Carlo SE\ntrue J in 10$^{-3}$ bit", title_fontsize=6.5)
fig.tight_layout(h_pad=0.8, w_pad=0.6)
savefig(fig, "fig1_bias_vs_n")

# (ii) sd against n
fig, axs = plt.subplots(2, 1, figsize=(W, 4.4), sharex=True)
for ax, src in zip(axs, ("gauss", "t10")):
    for e in ["impl", "vasicek_halfm", "knn4", "kde", "hist"]:
        s = iid[(iid.source == src) & (iid.estimator == e) & (iid.variant == "raw")].sort_values("n")
        st = STY[e]
        ax.plot(s.n, s.sd, color=st["color"], marker=st["marker"], ls=st["ls"])
    s0 = float(row(f"iid_{src}_n{N_MAIN}", "impl").sd)
    nn = np.array([NS[0], NS[-1]], float)
    ax.plot(nn, 1.55 * s0 * np.sqrt(N_MAIN / nn), color=GRAY, lw=0.6)
    ax.annotate(r"slope $-1/2$", (2600, 1.55 * s0 * math.sqrt(N_MAIN / 2600)), textcoords="offset points", xytext=(0, 1.5), ha="left", va="bottom", fontsize=6.5)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_ylabel("sd of one estimate (bit)")
    jt = float(iid[iid.source == src].J_true.iloc[0])
    ax.set_title(f"i.i.d. {names[src]} (true J = {jt:.4f} bit)" if jt else f"i.i.d. {names[src]} (true J = 0)", pad=3)
axs[1].set_xticks(NTICKS); axs[1].set_xticklabels(NLAB); axs[1].minorticks_off()
axs[1].set_xlabel("samples per channel, n")
axs[0].legend(handles=legend_handles(["impl", "vasicek_halfm", "knn4", "kde", "hist"]), frameon=False, ncol=2, loc="lower left",
              handlelength=2.6, columnspacing=1.0, borderaxespad=0.2)
fig.tight_layout(h_pad=0.8)
savefig(fig, "fig2_sd_vs_n")

# (iii) estimate against truth
fam = lambda s: "t" if s[0] == "t" else ("gg" if s.startswith("gg") else ("mix" if s.startswith("mix") else "other"))
FM = {"t": ("o", "Student t"), "gg": ("s", "gen. Gaussian"), "mix": ("D", "mixture"), "other": ("*", "Gaussian, Laplace, uniform")}
LT = 1e-3
fig, axs = plt.subplots(2, 1, figsize=(W, 5.4), sharex=True)
for ax, n in zip(axs, (N_MAIN, N_BIG)):
    lim = (-7e-3, 0.5)
    ax.plot(lim, lim, color=GRAY, lw=0.6, zorder=1)
    for e, v, col, filled in (("impl", "raw", INK, True), (BEST_E, BEST_V, STY[BEST_E]["color"], False)):
        s = iid[(iid.n == n) & (iid.estimator == e) & (iid.variant == v)]
        for f, (mk, _) in FM.items():
            q = s[s.source.map(fam) == f]
            ax.errorbar(q.J_true, q["mean"], yerr=q.sd, ls="none", marker=mk, color=col, mfc=col if filled else "white", mec=col, mew=0.7,
                        ms=5.0 if mk == "*" else 3.4, elinewidth=0.6, zorder=3 if filled else 4)
    ax.set_xscale("symlog", linthresh=LT, linscale=0.6); ax.set_yscale("symlog", linthresh=LT, linscale=0.6)
    ax.set_xlim(-3e-4, 0.5); ax.set_ylim(*lim)
    tk = [0, 1e-3, 1e-2, 1e-1]
    ax.set_xticks(tk); ax.set_xticklabels(["0", "0.001", "0.01", "0.1"]); ax.set_yticks([-1e-3] + tk); ax.set_yticklabels(["\u22120.001", "0", "0.001", "0.01", "0.1"])
    ax.minorticks_off()
    ax.set_ylabel("estimated J (bit)")
    ax.set_title(f"n = {n:,}", pad=3)
axs[1].set_xlabel("true J (bit); axes linear below 0.001")
h = [Line2D([], [], ls="none", marker="o", color=INK, label="impl (project)"),
     Line2D([], [], ls="none", marker="o", color=STY[BEST_E]["color"], mfc="white", label=f"{STY[BEST_E]['label']}, calibrated"),
     Line2D([], [], color=GRAY, lw=0.6, label="estimate = truth")] + \
    [Line2D([], [], ls="none", marker=mk, color=GRAY, ms=5.0 if mk == "*" else 3.4, label=lab) for mk, lab in FM.values()]
axs[1].legend(handles=h, frameon=False, loc="lower right", borderaxespad=0.1, labelspacing=0.3,
              title="points: mean over replicates\nbars: $\\pm$1 sd of one estimate", title_fontsize=6.5)
fig.tight_layout(h_pad=0.8)
savefig(fig, "fig3_estimate_vs_true")

# (iv) AR(1): bias against rho per layout
lay = [(48, 256, 256), (400, 512, 512), (256, 512, 512), (1024, 512, 128), (4096, 512, 32)]
fig, axs = plt.subplots(3, 2, figsize=(W, 5.1))
slots = [axs[0, 0], axs[1, 0], axs[1, 1], axs[2, 0], axs[2, 1]]
AR_E = [("impl", "raw"), ("knn4", "cal"), ("kde", "cal"), ("hist", "cal")]
for ax, (S, T, k) in zip(slots, lay):
    for j, (e, v) in enumerate(AR_E):
        s = ar[(ar.dist == "gauss") & (ar.S == S) & (ar.keep == k) & (ar.estimator == e) & (ar.variant == v)].sort_values("rho")
        eb(ax, s.rho + 0.012 * (j - 1.5), MB * s.bias, 2 * MB * s.se_bias, e)
    ax.axhline(0, color=INK, lw=0.5)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 0.95]); ax.set_xticklabels(["0", ".25", ".5", ".75", ".95"]); ax.set_xticks([0.9], minor=True); ax.set_xlim(-0.06, 1.01)
    ax.set_title(f"{S:,} seq. $\\times$ {T} tokens\n" + ("all positions" if k == T else f"{k} of {T} positions kept"), fontsize=6.8, pad=3)
    ax.text(0.04, 0.04, f"n = {S * k:,}", transform=ax.transAxes, fontsize=6.5, color="#52514e")
axs[0, 0].set_ylim(-2.5, 7.5)
for ax in slots[1:]:
    ax.set_ylim(-2.4, 2.4)
for ax in axs[:, 0]:
    ax.set_ylabel(r"bias (10$^{-3}$ bit)")
for ax in axs[2]:
    ax.set_xlabel(r"lag-1 correlation $\rho$")
axs[0, 1].axis("off")
h = legend_handles(["impl", "knn4", "kde", "hist"])
for hh, (e, v) in zip(h, AR_E):
    hh.set_label(STY[e]["label"] + ("" if e == "impl" else ", calibrated"))
axs[0, 1].legend(handles=h, loc="center", frameon=False, title="Gaussian AR(1), true J = 0\nbars: $\\pm$2 Monte Carlo SE", title_fontsize=6.5)
fig.tight_layout(h_pad=0.8, w_pad=0.6)
savefig(fig, "fig4_ar1_bias_vs_rho")

# (v) rounding and dither
fmts = ["f32", "f16", "bf16", "grid:0.003", "grid:0.01", "grid:0.03", "grid:0.1"]
flab = ["float32", "float16", "bfloat16", "0.003", "0.01", "0.03", "0.1"]
RO_E = [("impl", "raw"), ("knn4", "raw"), ("kde", "cal"), ("hist", "cal")]
fig, axs = plt.subplots(2, 2, figsize=(W, 4.6), sharex=True, sharey=True)
for i, n in enumerate((N_MAIN, N_BIG)):
    for j, mu in enumerate((0.0, 5.0)):
        ax = axs[i, j]
        for q, (e, v) in enumerate(RO_E):
            for dth in (0, 1):
                s = ro[(ro.n == n) & (ro.mu == mu) & (ro.dither == dth) & (ro.estimator == e) & (ro.variant == v)].set_index("mode").loc[fmts]
                st = STY[e]
                ax.plot(np.arange(len(fmts)) + 0.16 * (q - 1.5), s["mean"].values, ls="none", marker=st["marker"], color=st["color"],
                        mfc="white" if dth else st["color"], mew=0.7, ms=3.6, zorder=3 - dth)
        ax.axhline(0, color=INK, lw=0.5)
        ax.axvline(2.5, color=GRID, lw=0.8)
        ax.set_yscale("symlog", linthresh=1e-3, linscale=0.6); ax.set_ylim(-2.5e-3, 3e3)
        ax.set_yticks([-1e-3, 0, 1e-3, 1e-2, 1e-1, 1, 10, 100, 1000]); ax.set_yticklabels(["\u22120.001", "0", "0.001", "0.01", "0.1", "1", "10", "100", "1000"])
        ax.minorticks_off()
        ax.set_xticks(range(len(fmts))); ax.set_xticklabels(flab, rotation=55, ha="right", rotation_mode="anchor")
        ax.set_title(f"n = {n:,}\nchannel mean = {'0' if mu == 0 else '5 sd'}", fontsize=6.8, pad=3)
for ax in axs[:, 0]:
    ax.set_ylabel("mean estimated J (bit)")
fig.supxlabel("stored format, or step of a uniform grid in sd units", fontsize=7.5, x=0.56, y=0.005)
h = [Line2D([], [], ls="none", marker=STY[e]["marker"], color=STY[e]["color"], label=STY[e]["label"].replace(" (project)", "")) for e, _ in RO_E] + \
    [Line2D([], [], ls="none", marker="o", color=GRAY, label="as rounded"), Line2D([], [], ls="none", marker="o", color=GRAY, mfc="white", label="dithered")]
fig.legend(handles=h, loc="upper center", ncol=3, frameon=False, columnspacing=1.2, handletextpad=0.3, bbox_to_anchor=(0.54, 1.0))
fig.tight_layout(h_pad=0.8, w_pad=0.6, rect=(0, 0, 1, 0.92))
savefig(fig, "fig5_rounding_dither")


# ---------------------------------------------------------------------------------------------------- numbers.tex
def fmt(v, nd):
    s = f"{v:.{nd}f}"
    return "0" if float(s) == 0 and nd == 0 else s


M = []                                                                         # (name, value string, comment)


def macro(name, v, nd, comment):
    M.append((name, fmt(v, nd), comment))


r = row("iid_gauss_n1536", "impl");   macro("EstImplSdGaussGroup", r.sd, 4, "sd of one impl estimate (bit), iid_gauss_n1536 (group size of the 12 models), R=200")
r = row("iid_gauss_n12288", "impl");  macro("EstImplSdGaussMain", r.sd, 4, "sd of one impl estimate (bit), iid_gauss_n12288, R=200")
r = row("iid_gauss_n204800", "impl"); macro("EstImplSdGaussLarge", r.sd, 5, "sd of one impl estimate (bit), iid_gauss_n204800, R=100")
for tag, n, nd in (("Group", 1536, 4), ("Main", 12288, 5), ("Large", 204800, 5)):
    r = row(f"iid_gauss_n{n}", "impl")
    macro(f"EstRefOffset{tag}", r["mean"], nd, f"offset of the 8-column reference = mean impl estimate (bit) on iid_gauss_n{n}, R={r.R}")
    macro(f"EstRefOffset{tag}SE", r.se_mean, nd, f"Monte Carlo standard error of EstRefOffset{tag}")
q_ = ref[ref.n == N_MAIN].iloc[0]
macro("EstRefOffsetMainPooled", q_.pooled_offset_bits, 5, f"same offset (bit) pooled over the {int(q_.pooled_configs)} configurations with i.i.d. Gaussian samples at n=12288 (R={int(q_.pooled_R)} in total; see tables/reference_offset_pooled_by_family.csv)")
macro("EstRefOffsetMainPooledSE", q_.pooled_se, 5, f"Monte Carlo standard error of EstRefOffsetMainPooled (heterogeneity between configurations: chi2 {q_.heterogeneity_chi2:.1f}, {int(q_.heterogeneity_dof)} d.o.f., p {q_.heterogeneity_p:.2f})")
r = row("iid_t10_n12288", "impl");    macro("EstImplBiasTtenMain", r.bias, 4, f"impl bias (bit), iid_t10_n12288 (true J {r.J_true:.4f}), SE {r.se_bias:.4f}")
r = row("iid_t30_n12288", "impl");    macro("EstImplMeanTthirtyMain", r["mean"], 4, f"impl mean estimate (bit), iid_t30_n12288 (true J {r.J_true:.4f}), SE {r.se_bias:.4f}")
r = row("iid_gg3.0_n12288", "impl");  macro("EstImplBiasGGthreeMain", r.bias, 4, f"impl bias (bit), iid_gg3.0_n12288 (true J {r.J_true:.4f}), SE {r.se_bias:.4f}")
r = row("iid_t10_n131072", "impl");   macro("EstImplBiasTtenBig", r.bias, 4, f"impl bias (bit), iid_t10_n131072 (true J {r.J_true:.4f}), SE {r.se_bias:.4f}")
s = iid[(iid.ev == "impl_raw") & (iid.n == N_MAIN) & iid.source.isin(SMALL)]
macro("EstSmallJMaxAbsBiasMain", s.bias.abs().max(), 4, f"largest |bias| of impl (bit) over the 8 sources with true J 0.001-0.02 bit at n=12288 (source {s.loc[s.bias.abs().idxmax(), 'source']})")
r = row("iid_t10_n12288", BEST_E, BEST_V);     macro("EstBestAltBiasTtenMain", r.bias, 4, f"bias (bit) of the best alternative ({BEST}), iid_t10_n12288, SE {r.se_bias:.4f}")
r = row("iid_uniform_n12288", BEST_E, BEST_V); macro("EstBestAltBiasUniformMain", r.bias, 3, f"bias (bit) of the best alternative ({BEST}), iid_uniform_n12288 (true J {r.J_true:.4f}), SE {r.se_bias:.4f}")
r = row("ar1_gauss_rho0.9_S48_T256_keep256", "impl");    macro("EstImplBiasArNinetyMain", r.bias, 4, f"impl bias (bit), ar1_gauss_rho0.9_S48_T256_keep256 (true J 0), SE {r.se_bias:.4f}")
r = row("ar1_gauss_rho0.95_S48_T256_keep256", "impl");   macro("EstImplBiasArNinetyFiveMain", r.bias, 4, f"impl bias (bit), ar1_gauss_rho0.95_S48_T256_keep256 (true J 0), SE {r.se_bias:.4f}")
r = row("ar1_gauss_rho0.95_S256_T512_keep512", "impl");  macro("EstImplBiasArNinetyFiveFull", r.bias, 5, f"impl bias (bit), ar1_gauss_rho0.95_S256_T512_keep512 (n=131072, all positions), SE {r.se_bias:.5f}")
r = row("ar1_gauss_rho0.95_S4096_T512_keep32", "impl");  macro("EstImplBiasArNinetyFiveThin", r.bias, 5, f"impl bias (bit), ar1_gauss_rho0.95_S4096_T512_keep32 (n=131072, 32 of 512 positions), SE {r.se_bias:.5f}")
r = row("offset_icc0.5_S48_T256_keep256", "impl");       macro("EstImplBiasOffsetHalfMain", r.bias, 4, f"impl bias (bit), offset_icc0.5_S48_T256_keep256 (true J 0), SE {r.se_bias:.4f}")
r = row("round_grid0.1_mu0.0_dither0_n12288", "impl");   macro("EstImplGridTenthMain", r["mean"], 1, f"impl mean estimate (bit), round_grid0.1_mu0.0_dither0_n12288 (Gaussian on a grid of 0.1 sd, {100 * r.distinct:.2f}% distinct values)")
r = row("round_grid0.1_mu0.0_dither1_n12288", "impl");   macro("EstImplGridTenthDitherMain", r["mean"], 4, f"impl mean estimate (bit), round_grid0.1_mu0.0_dither1_n12288 (same with uniform dither of one step), SE {r.se_mean:.4f}")
r = row("round_bf16_mu5.0_dither0_n12288", "impl");      macro("EstImplBfSixteenMuFiveMain", r["mean"], 3, f"impl mean estimate (bit), round_bf16_mu5.0_dither0_n12288 (bfloat16, mean 5 sd, {100 * r.distinct:.1f}% distinct values), SE {r.se_mean:.4f}")
c = clip[(clip.source == "gauss") & (clip.n == N_MAIN)].iloc[0]
macro("EstClipFloorMain", c.mean_clipped_at_0, 4, "mean of max(impl, 0) (bit) over the 200 replicates of iid_gauss_n12288 (true J 0): floor of any average of clipped estimates")

with open(os.path.join(HERE, "numbers.tex"), "w") as f:
    f.write("% Key numbers of the estimator validation; generated by results/estimator_validation/analyze.py from summary.csv and raw/*.npz.\n"
            "% All values in bits. Configuration names refer to rows of summary.csv; R = Monte Carlo replicates; SE = Monte Carlo standard error.\n")
    for name, val, comment in M:
        f.write(f"\\newcommand{{\\{name}}}{{\\ensuremath{{{val}}}}} % {comment}\n")
print(f"wrote numbers.tex ({len(M)} macros)")


# ---------------------------------------------------------------------------------------------------- dump for the report
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500); pd.set_option("display.max_columns", 40)
with open(os.path.join(TAB, "report_numbers.txt"), "w") as f:
    P = lambda *a: print(*a, file=f)
    P("Generated by analyze.py; plain-text dump of the numbers quoted in docs/ESTIMATOR_AUDIT.md.\n")
    P("best alternative:", BEST, " small-J RMS RMSE (bit):", {k: round(v, 6) for k, v in sorted(score.items(), key=lambda kv: kv[1])})
    P("max |ebrahimi_cal - vasicek_cal| bias over all configurations:", EBR_MAXDIFF)
    P("\nREFERENCE OFFSET (impl on i.i.d. Gaussian)\n", ref.to_string(index=False, float_format=lambda v: f"{v:.6f}"))
    P("\nREFERENCE OFFSET, pooled by family\n", refp.to_string(index=False, float_format=lambda v: f"{v:.6f}"))
    P("\nRESOLUTION (small true J), impl and best alternative\n", main[cols].to_string(index=False, float_format=lambda v: f"{v:.5f}"))
    q = res[res.n.isin([1536, 204800]) & res.ev.isin(["impl_raw", BEST])].sort_values(["n", "J_true", "estimator"])
    P("\nRESOLUTION at n = 1536 and 204800\n", q[cols].to_string(index=False, float_format=lambda v: f"{v:.5f}"))
    q = iid[iid.ev.isin(["impl_raw", BEST, "knn4_raw"]) & iid.n.isin([N_MAIN, N_BIG]) & ~iid.source.isin(SMALL)].sort_values(["n", "J_true", "estimator"])
    P("\nOTHER I.I.D. SOURCES\n", q[["source", "J_true", "n", "R", "estimator", "variant", "mean", "bias", "se_bias", "sd", "rmse"]].to_string(index=False, float_format=lambda v: f"{v:.5f}"))
    P("\nSD SCALING (impl / kde / hist / knn4; gauss and t10)\n", sdsc[sdsc.source.isin(["gauss", "t10", "laplace"])].to_string(index=False, float_format=lambda v: f"{v:.5f}"))
    P("\nESTIMATOR COMPARISON\n", cmp_.to_string(index=False, float_format=lambda v: f"{v:.5f}"))
    q = ar[(ar.dist == "gauss") & ar.ev.isin(["impl_raw", "kde_cal", "hist_cal", "knn4_cal"])]
    P("\nAR(1) GAUSSIAN\n", q[["layout", "n", "R", "rho", "estimator", "variant", "bias", "se_bias", "bias_within_2se", "sd"]].to_string(index=False, float_format=lambda v: f"{v:.6f}"))
    q = ar[(ar.dist != "gauss") & ar.ev.isin(["impl_raw"])]
    P("\nAR(1) LAPLACE / UNIFORM, impl\n", q[["dist", "layout", "n", "R", "rho", "bias", "se_bias", "sd"]].to_string(index=False, float_format=lambda v: f"{v:.6f}"))
    q = of[of.ev.isin(["impl_raw", "kde_cal", "hist_cal", "knn4_cal"])]
    P("\nOFFSET\n", q[["layout", "n", "R", "icc", "estimator", "variant", "bias", "se_bias", "bias_within_2se", "sd"]].to_string(index=False, float_format=lambda v: f"{v:.6f}"))
    q = ro[ro.ev.isin(["impl_raw", "knn4_raw", "kde_cal", "hist_cal"])]
    P("\nROUNDING\n", q[["n", "mu", "format", "dither", "distinct", "R", "estimator", "variant", "mean", "se_bias", "sd"]].to_string(index=False, float_format=lambda v: f"{v:.6g}"))
    P("\nNEGATIVE ESTIMATES / CLIPPING (impl)\n", clip[clip.n.isin([1536, N_MAIN, N_BIG, 204800]) & clip.J_true.lt(0.02)].to_string(index=False, float_format=lambda v: f"{v:.5f}"))
    P("\nMACROS")
    for name, val, comment in M:
        P(f"  \\{name} = {val}   % {comment}")
print("wrote tables/report_numbers.txt")
