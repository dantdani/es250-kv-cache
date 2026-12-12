#!/usr/bin/env python3
"""
Figures, LaTeX tables and LaTeX number macros from the analyze_stream.py tables. Safe to re-run while runs arrive:
everything is built from whatever subset of runs exists; missing models / datasets are left out and listed on stdout.

    python make_stream_figs.py --analysis ../results/analysis --out ../results/figures_stream

Reads   <analysis>/runs.csv, source.csv, convergence.csv, bounds.csv, cross.csv, per_channel/<model>__<dataset>.npz
Writes  <out>/F*.pdf + F*.png (200 dpi), <out>/tables/T*.tex (booktabs fragments), <out>/numbers_stream.tex, <out>/README.md

Conventions (definitions are in the docstring of analyze_stream.py)
  * Every number comes from the files above. Nothing is interpolated or extrapolated; a quantity that cannot be read
    is left out of figures/tables, and its macro is written as \\textbf{??} with a "MISSING" comment.
  * Layer group "deeper" (all layers but the first) everywhere; atomic channels are excluded from J as in the CSVs.
  * "Main dataset" is --dataset (c4). stories260k has its TinyStories stream as stand-in when it has no run on the
    main dataset; it is then marked with a dagger in every figure and table (--no-standin switches this off).
  * One fixed colour + marker per model in every figure (hue = model family, light -> dark = small -> large);
    legends and rows are ordered by parameter count. The counts below are nominal and only used for this ordering.
  * At most 2 CPU threads; no network; only the csv module, numpy and matplotlib are needed (no pandas).
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
    try:
        _ok = 1 <= int(os.environ.get(_v, "")) <= 2
    except ValueError:
        _ok = False
    if not _ok:
        os.environ[_v] = "2"

import argparse, csv, math, sys, traceback, warnings
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
try:                                             # the project's style: palette, ink colours, recessive axes
    import figstyle as _fs
    INK, INK2, GRID, NEUTRAL = _fs.INK, _fs.INK2, _fs.GRID, _fs.NEUTRAL
except Exception:                                # clean equivalent when figstyle.py is not next to this script
    import matplotlib
    matplotlib.use("Agg")
    INK, INK2, GRID, NEUTRAL = "#0b0b0b", "#52514e", "#e4e3de", "#8a897f"
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

# paper sizes: white background, exact column widths (no tight bbox), small but readable type, embedded TrueType fonts
plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white", "savefig.bbox": "standard",
    "figure.constrained_layout.use": True, "figure.dpi": 110, "savefig.dpi": 200, "pdf.fonttype": 42, "ps.fonttype": 42,
    "font.family": "DejaVu Sans", "font.size": 7, "axes.labelsize": 7, "axes.titlesize": 7.5, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "axes.titlepad": 3, "legend.fontsize": 6.3, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
    "axes.edgecolor": NEUTRAL, "axes.labelcolor": INK, "text.color": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.45, "axes.axisbelow": True, "lines.linewidth": 1.1, "lines.markersize": 3.2, "legend.frameon": False,
    "legend.handlelength": 1.9, "legend.labelspacing": 0.32, "legend.columnspacing": 1.1, "legend.handletextpad": 0.5,
    "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "xtick.minor.visible": False, "ytick.minor.visible": False, "hatch.linewidth": 0.5,
})
W1, W2 = 3.4, 7.0                                # single / double column width (inches)

# tag: (label, nominal parameters in millions [ordering only], colour, marker)
MODELS = {
    "stories260k":  ("stories260K",    0.26,   "#52514e", "X"),
    "gpt2":         ("GPT-2",          124.0,  "#f0a37a", "o"),
    "smol135m":     ("SmolLM2-135M",   135.0,  "#63cfa6", "o"),
    "gpt2medium":   ("GPT-2 medium",   355.0,  "#eb6834", "s"),
    "smol360m":     ("SmolLM2-360M",   362.0,  "#1baf7a", "s"),
    "qwen05b":      ("Qwen2.5-0.5B",   494.0,  "#86b6ef", "o"),
    "gpt2large":    ("GPT-2 large",    774.0,  "#b0441a", "^"),
    "tinyllama11b": ("TinyLlama-1.1B", 1100.0, "#d55181", "v"),
    "qwen15b":      ("Qwen2.5-1.5B",   1540.0, "#2a78d6", "s"),
    "gpt2xl":       ("GPT-2 XL",       1560.0, "#74290b", "D"),
    "smol17b":      ("SmolLM2-1.7B",   1710.0, "#0a6b48", "^"),
    "mistral7b":    ("Mistral-7B",     7240.0, "#6250d6", "P"),
    "qwen7b":       ("Qwen2.5-7B",     7620.0, "#104281", "^"),
}
SMALL = "stories260k"                            # reported separately from the "larger" models in the macros
STANDIN = {"stories260k": "tinystories_stream"}  # stand-in for the main dataset
# tag: (figure label, LaTeX label, marker, filled)
DATASETS = {
    "wikitext2_orig":      ("WikiText-2, 48 x 256 (original)", "WikiText-2 (orig.)",     "D", False),
    "c4":                  ("C4",                              "C4",                     "o", True),
    "wikitext2":           ("WikiText-2",                      "WikiText-2",             "s", True),
    "fineweb_edu":         ("FineWeb-Edu",                     "FineWeb-Edu",            "^", True),
    "pg19":                ("PG-19",                           "PG-19",                  "v", True),
    "generated":           ("model-generated",                 "generated",              "P", True),
    "syn_unigram":         ("synthetic unigram",               "syn. unigram",           "X", True),
    "syn_uniform":         ("synthetic uniform",               "syn. uniform",           "*", True),
    "tinystories_stream":  ("TinyStories",                     "TinyStories",            "h", True),
    "tinystories_orig400": ("TinyStories, 400 seq.",           "TinyStories (400 seq.)", "p", False),
}
SOURCES = (("keys", "K", "Keys"), ("values", "V", "Values"))
FORMATS = ("int:4:32", "int:8:32", "pow2:8:8:per_token")
FMT_LABEL = {"int:4:32": "int:4:32", "int:8:32": "int:8:32", "pow2:8:8:per_token": "pow2:8:8 (FPGA)"}
LAGS = (1, 2, 3, 4, 8, 16, 32, 64, 128)          # rows of <w>_ac; verified against source.csv ac{1,8,32,128}_p50 per run
CDF_MODELS = ("qwen7b", "smol360m", "qwen05b", "gpt2", "stories260k")
N_FIRST, N_LAST = 48, 4096                       # snapshots compared in the macros
DAGGER = "\N{DAGGER}"                            # marks a model shown on its stand-in dataset
STR_COLS = {"model", "dataset", "source", "group", "estimator", "format", "hf_model", "dtype"}
NAN = float("nan")


# ------------------------------------------------------------------------------------------------ small helpers
def fin(x):
    return isinstance(x, (int, float)) and math.isfinite(x)


def read_csv(path):
    """-> list of dicts (numbers as float, empty cells as nan), or None when the file does not exist."""
    if not os.path.exists(path):
        return None
    rows = []
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            d = {}
            for k, v in r.items():
                if k in STR_COLS:
                    d[k] = v
                else:
                    try:
                        d[k] = float(v) if v not in ("", None) else NAN
                    except ValueError:
                        d[k] = NAN
            rows.append(d)
    return rows


def sel(rows, **eq):
    return [r for r in (rows or []) if all(r.get(k) == v for k, v in eq.items())]


def one(rows, **eq):
    x = sel(rows, **eq)
    return x[-1] if x else None


def g(row, col):
    v = row.get(col, NAN) if row else NAN
    return v if fin(v) else NAN


def tint(hexcol, frac):
    """blend a colour towards white (frac = share of white)."""
    c = np.array([int(hexcol[i:i + 2], 16) for i in (1, 3, 5)], float)
    return "#%02x%02x%02x" % tuple(int(round(v)) for v in c + (255 - c) * frac)


def sig(x, n=2):
    """plain decimal string with n significant digits (no exponent)."""
    if not fin(x):
        return None
    if x == 0:
        return "0"
    return f"{x:.{max(n - 1 - int(math.floor(math.log10(abs(x)))), 0)}f}"


def fx(x, nd):
    return f"{x:.{nd}f}" if fin(x) else None


def tex_num(s):
    return "--" if s is None else "$" + s + "$"


def tex_int(x):
    return "--" if not fin(x) else "$" + f"{int(round(x)):,}".replace(",", "{,}") + "$"


def tex_esc(s):
    for a, b in (("\\", r"\textbackslash{}"), ("_", r"\_"), ("%", r"\%"), ("&", r"\&"), ("#", r"\#")):
        s = s.replace(a, b)
    return s


def write_text(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".tmp", "w") as f:
        f.write(text)
    os.replace(path + ".tmp", path)


class Ctx:
    def __init__(self, a):
        self.a, self.main, self.out = a, a.dataset, a.out
        A = a.analysis
        self.runs_rows = read_csv(os.path.join(A, "runs.csv"))
        self.source = read_csv(os.path.join(A, "source.csv"))
        self.conv = read_csv(os.path.join(A, "convergence.csv"))
        self.bounds = read_csv(os.path.join(A, "bounds.csv"))
        self.cross = read_csv(os.path.join(A, "cross.csv"))
        self.runs = {(r["model"], r["dataset"]): r for r in (self.runs_rows or [])}
        self.written, self.skipped, self.failed, self.notes = [], [], [], []
        seen = []
        for t in (self.runs_rows, self.source, self.conv, self.bounds, self.cross):
            for r in t or []:
                if r["model"] not in seen:
                    seen.append(r["model"])
        self.unknown = [m for m in seen if m not in MODELS]
        self.order = sorted(MODELS, key=lambda m: MODELS[m][1]) + self.unknown   # by size; unknown tags last
        self.ds_order = list(DATASETS)
        for t in (self.runs_rows, self.source, self.conv, self.bounds, self.cross):
            for r in t or []:
                if r["dataset"] not in self.ds_order:
                    self.ds_order.append(r["dataset"])
        self._npz = {}

    # ---- identity
    def color(self, m):
        return MODELS[m][2] if m in MODELS else NEUTRAL

    def marker(self, m):
        return MODELS[m][3] if m in MODELS else "*"

    def label(self, m, d=None, ref=None):
        """figure label; a dagger marks a model shown on a stand-in dataset d instead of the figure's dataset ref."""
        return (MODELS[m][0] if m in MODELS else m) + (DAGGER if d is not None and d != (ref or self.main) else "")

    def dagger_handles(self, ents, ref=None):
        """legend entry that explains the dagger (empty list when no stand-in dataset is shown)."""
        st = sorted({d for m, d in ents if d is not None and d != (ref or self.main)})
        return [Line2D([], [], ls="", label=DAGGER + " on " + ", ".join(self.ds_label(d) for d in st) + f", not {self.ds_label(ref or self.main)}")] if st else []

    def ds_label(self, d, tex=False):
        return DATASETS[d][1 if tex else 0] if d in DATASETS else (tex_esc(d) if tex else d)

    def note(self, s):
        if s not in self.notes:
            self.notes.append(s)
            print("  note:", s)

    # ---- which (model, dataset) pairs stand for "the main dataset" in a table
    def entries(self, table, ds=None, **flt):
        ds = ds or self.main
        out = []
        for m in self.order:
            for d in [ds] + ([STANDIN[m]] if ds == self.main and m in STANDIN and not self.a.no_standin else []):
                if any(r["model"] == m and r["dataset"] == d and all(r.get(k) == v for k, v in flt.items()) for r in table or []):
                    out.append((m, d))
                    break
        return out

    def npz(self, m, d):
        key = (m, d)
        if key not in self._npz:
            p = os.path.join(self.a.analysis, "per_channel", f"{m}__{d}.npz")
            z = None
            if os.path.exists(p):
                try:
                    z = np.load(p)
                    _ = z.files
                except Exception as e:                       # e.g. a file that is being written right now
                    self.note(f"cannot read {os.path.basename(p)} ({type(e).__name__}); left out")
                    z = None
            self._npz[key] = z
        return self._npz[key]

    def npz_entries(self, ds=None):
        ds = ds or self.main
        out = []
        for m in self.order:
            for d in [ds] + ([STANDIN[m]] if ds == self.main and m in STANDIN and not self.a.no_standin else []):
                if self.npz(m, d) is not None:
                    out.append((m, d))
                    break
        return out

    # ---- output
    def save(self, fig, name):
        os.makedirs(self.out, exist_ok=True)
        base = os.path.join(self.out, name)
        fig.savefig(base + ".pdf.tmp", format="pdf", metadata={"CreationDate": None})
        fig.savefig(base + ".png.tmp", format="png", dpi=200)
        os.replace(base + ".pdf.tmp", base + ".pdf")
        os.replace(base + ".png.tmp", base + ".png")
        plt.close(fig)
        self.written += [name + ".pdf", name + ".png"]
        print("wrote", name + ".pdf / .png")


def model_handles(ctx, ents, ref=None):
    return [Line2D([], [], color=ctx.color(m), marker=ctx.marker(m), ls="-", lw=1.1, markersize=3.6,
                   markeredgecolor="white", markeredgewidth=0.3, label=ctx.label(m, d, ref)) for m, d in ents]


def model_rows(ctx, ax, ents, labels=True):
    """models as rows (smallest on top), light alternating bands instead of horizontal grid lines."""
    n = len(ents)
    ax.set_yticks(range(n))
    if labels:
        ax.set_yticklabels([ctx.label(m, d) for m, d in ents])
    ax.set_ylim(n - 0.5, -0.5)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="y", visible=False)
    for i in range(0, n, 2):
        ax.axhspan(i - 0.5, i + 0.5, color="#f5f5f3", lw=0, zorder=0)


def use_log(vals):
    v = [x for x in vals if fin(x)]
    return bool(v) and min(v) > 0 and max(v) / min(v) >= 5


def plain_log(ax, which):
    """log axis with plain-number tick labels at 1-2-5 steps."""
    (ax.set_xscale if which == "x" else ax.set_yscale)("log")
    axis = ax.xaxis if which == "x" else ax.yaxis
    axis.set_major_locator(mticker.LogLocator(base=10, subs=(1.0, 2.0, 5.0), numticks=15))
    axis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:g}"))
    axis.set_minor_locator(mticker.NullLocator())


# ------------------------------------------------------------------------------------------------ F1 convergence
def fig_convergence(ctx, ds):
    conv = ctx.conv
    ents = ctx.entries(conv, ds, group="deeper", estimator="vasicek")
    nsn = {(m, d): len({r["n_seqs"] for r in sel(conv, model=m, dataset=d, group="deeper", estimator="vasicek", source="keys")}) for m, d in ents}
    if not ents or max(nsn.values()) < 3:
        return f"no model with >= 3 snapshots on {ds}"
    fig, axs = plt.subplots(1, 2, figsize=(W2, 2.6), sharex=True)
    xs, full_x, sub_x, any_se, ys = set(), set(), set(), False, []
    for ax, (src, _, title) in zip(axs, SOURCES):
        yall = []
        for m, d in ents:
            col, mk = ctx.color(m), ctx.marker(m)
            T = g(ctx.runs.get((m, d)), "seq_len")
            for est, ls, lw, zo in (("hist", (0, (2.6, 1.4)), 0.75, 2), ("vasicek", "-", 1.1, 3)):
                rows = sorted((r for r in sel(conv, model=m, dataset=d, source=src, group="deeper", estimator=est) if fin(r["J_p50"])),
                              key=lambda r: r["n_seqs"])
                if not rows:
                    continue
                x = np.array([r["n_seqs"] for r in rows]); y = np.array([r["J_p50"] for r in rows])
                ax.plot(x, y, ls=ls, lw=lw, color=col, zorder=zo)
                yall += list(y)
                if est != "vasicek":
                    continue
                xs |= set(x)
                if fin(T):
                    full = np.array([r["positions_per_seq"] >= T for r in rows])
                    full_x |= set(x[full]); sub_x |= set(x[~full])
                else:
                    full = np.ones(len(x), bool)
                    ctx.note(f"{m}/{d}: seq_len not in runs.csv, cannot tell which snapshots subsample positions")
                ax.scatter(x[full], y[full], marker=mk, s=15, facecolor=col, edgecolor="white", linewidth=0.4, zorder=5)
                ax.scatter(x[~full], y[~full], marker=mk, s=13, facecolor="white", edgecolor=col, linewidth=0.8, zorder=5)
                se = np.array([g(r, "J_p50_se") for r in rows])
                ok = np.isfinite(se)
                if ok.any():
                    any_se = True
                    ax.errorbar(x[ok], y[ok], yerr=se[ok], fmt="none", ecolor=INK, elinewidth=0.6, capsize=1.6, capthick=0.6, zorder=6)
                    yall += list(y[ok] + se[ok]) + list(y[ok] - se[ok])
        ax.set_title(title)
        ax.set_xscale("log")
        ax.grid(axis="x", visible=False)
        ys.append(yall)
    if not xs:
        plt.close(fig)
        return f"no finite Vasicek medians on {ds}"
    logy = use_log(ys[0] + ys[1])                              # one kind of y scale for both panels; headroom for the region labels
    for ax, yall in zip(axs, ys):
        if logy and yall:
            plain_log(ax, "y")
            lo, hi = min(yall), max(yall)
            ax.set_ylim(lo / 1.12, hi * (hi / lo) ** 0.16)
        elif yall:
            lo, hi = min(min(yall), 0.0), max(yall)
            ax.set_ylim(lo - 0.03 * (hi - lo) if lo < 0 else 0.0, hi + 0.16 * (hi - lo))
    xt = sorted(xs)
    for ax in axs:
        ax.set_xticks(xt); ax.set_xticklabels([f"{int(v):,}" for v in xt]); ax.xaxis.set_minor_locator(mticker.NullLocator())
        ax.set_xlim(xt[0] / 1.25, xt[-1] * 1.25)
        ax.set_xlabel("sequences in the sample")
    split = bool(full_x and sub_x and max(full_x) < min(sub_x))  # same split for every model: mark it on the axis
    axs[0].set_ylabel("median entropy deficit $J$ (bits)")
    h = model_handles(ctx, ents, ds)
    h += [Line2D([], [], ls="", label=" "),
          Line2D([], [], color=NEUTRAL, ls="-", lw=1.1, label="Vasicek estimator"),
          Line2D([], [], color=NEUTRAL, ls=(0, (2.6, 1.4)), lw=0.75, label="histogram estimator")]
    if full_x:
        h.append(Line2D([], [], color=NEUTRAL, marker="o", ls="", markersize=3.6, label="every position of a sequence"))
    if sub_x:
        h.append(Line2D([], [], color=NEUTRAL, marker="o", ls="", markersize=3.4, markerfacecolor="white", markeredgewidth=0.8,
                        label="random subset of positions" + (" (shaded)" if split else "")))
    if any_se:
        h.append(Line2D([], [], color=INK, marker="|", ls="", markersize=5, markeredgewidth=0.6, label="± jackknife s.e."))
    fig.legend(handles=h + ctx.dagger_handles(ents, ds), loc="outside right center", handlelength=2.3)
    if split:
        fig.draw_without_rendering()                             # the axes width is known only after the layout
        b, x0, x1 = math.sqrt(max(full_x) * min(sub_x)), xt[0] / 1.25, xt[-1] * 1.25
        for ax in axs:
            ax.axvspan(b, x1, color="#efeeea", lw=0, zorder=0)
            wid = ax.get_position().width * W2 / math.log(x1 / x0)                     # inches per e-fold of x
            for lo_, hi_, txt in ((x0, b, "every position"), (b, x1, "random subset")):
                if wid * math.log(hi_ / lo_) > 0.052 * len(txt) + 0.08:              # label a region only where the text fits
                    ax.text(math.sqrt(lo_ * hi_), 0.985, txt, transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=6, color=INK2)
    ctx.save(fig, f"F1_convergence_{ds}")


# ------------------------------------------------------------------------------------------------ F2 text sources
def fig_sources(ctx):
    src = sel(ctx.source, group="deeper")
    rows = [r for r in src if fin(r.get("J_vasicek_p50", NAN))]
    if not rows:
        return "source.csv has no J_vasicek_p50 for the deeper layers"
    models = [m for m in ctx.order if sel(rows, model=m)]
    dsets = [d for d in ctx.ds_order if sel(rows, dataset=d)]
    ents = [(m, None) for m in models]
    off = {d: (j - (len(dsets) - 1) / 2) * (0.62 / max(len(dsets) - 1, 1)) for j, d in enumerate(dsets)}
    fig, axs = plt.subplots(1, 2, figsize=(W1, 0.215 * len(models) + 0.75 + 0.13 * math.ceil(len(dsets) / 2)), sharey=True, sharex=True)
    xall = []
    for ax, (s, _, title) in zip(axs, SOURCES):
        for i, m in enumerate(models):
            for d in dsets:
                r = one(rows, model=m, dataset=d, source=s)
                if r is None:
                    continue
                x, se, y = r["J_vasicek_p50"], g(r, "J_vasicek_p50_se"), i + off[d]
                if fin(se):
                    ax.plot([x - se, x + se], [y, y], color=INK, lw=0.6, zorder=3, solid_capstyle="butt")
                mk, filled = DATASETS[d][2:] if d in DATASETS else ("*", True)
                ax.scatter([x], [y], marker=mk, s=15, facecolor=ctx.color(m) if filled else "white", edgecolor="white" if filled else ctx.color(m),
                           linewidth=0.35 if filled else 0.9, zorder=4)
                xall.append(x)
        model_rows(ctx, ax, ents)
        ax.set_title(title)
        ax.set_xlabel("median $J$ (bits)")
    if use_log(xall):
        plain_log(axs[0], "x")
        axs[0].set_xlim(min(xall) / 1.3, max(xall) * 1.3)
    h = []
    for d in dsets:
        mk, filled = DATASETS[d][2:] if d in DATASETS else ("*", True)
        h.append(Line2D([], [], color=INK2, marker=mk, ls="", markersize=3.8, markerfacecolor=INK2 if filled else "white",
                        markeredgewidth=0.3 if filled else 0.9, markeredgecolor="white" if filled else INK2, label=ctx.ds_label(d)))
    fig.legend(handles=h, loc="outside upper center", ncol=2, handlelength=1.0)
    ctx.save(fig, "F2_text_sources")


# ------------------------------------------------------------------------------------------------ F3 distribution of J
def channel_J(ctx, m, d, w, src):
    """per-channel Vasicek J of the last snapshot, deeper layers, atomic channels left out (as in source.csv)."""
    z = ctx.npz(m, d)
    need = ("cols", "layer", f"{w}_J_vasicek", f"{w}_distinct")
    if z is None or any(k not in z.files for k in need):
        return None
    J = np.asarray(z[f"{w}_J_vasicek"], np.float64)[-1]
    lay = np.asarray(z["layer"])[np.asarray(z["cols"])]
    x = J[(lay > 0) & (np.asarray(z[f"{w}_distinct"]) >= 0.9) & np.isfinite(J)]
    ref = g(one(ctx.source, model=m, dataset=d, source=src, group="deeper"), "J_vasicek_p50")
    if len(x) and fin(ref) and abs(float(np.median(x)) - ref) > 1e-5:
        ctx.note(f"{m}/{d} {src}: npz median J {np.median(x):.6f} differs from source.csv {ref:.6f} (files from different analysis passes?)")
    return x if len(x) else None


def fig_cdf(ctx):
    ents = [(m, d) for m, d in ctx.npz_entries() if m in CDF_MODELS]
    if not ents:
        return "no per_channel npz for the selected models"
    lo, hi, thr, sd = -0.01, 0.3, 0.01, ctx.a.est_sd
    fig, axs = plt.subplots(2, 1, figsize=(W1, 3.75), sharex=True)
    tgrid = np.linspace(-1.0, 1.0 + 2 * math.log10(hi / thr), 1600)        # dense in the linear and in the log part
    grid = np.where(np.abs(tgrid) <= 1, tgrid * thr, np.sign(tgrid) * thr * 10 ** ((np.abs(tgrid) - 1) / 2))
    drawn = []
    for ax, (src, w, title) in zip(axs, SOURCES):
        ax.axvspan(-2 * sd, 2 * sd, color="#d9d8d2", lw=0, zorder=1)
        ax.axvline(0, color=NEUTRAL, lw=0.6, zorder=2)
        for m, d in ents:
            x = channel_J(ctx, m, d, w, src)
            if x is None:
                continue
            xs = np.sort(x)
            ax.plot(grid, np.searchsorted(xs, grid, side="right") / len(xs), color=ctx.color(m), lw=1.2, zorder=3)
            if (m, d) not in drawn:
                drawn.append((m, d))
        ax.set_title(title)
        ax.set_xscale("symlog", linthresh=thr, linscale=0.62)
        ax.set_xlim(lo, hi); ax.set_ylim(0, 1.0)
        ax.set_xticks([-0.01, 0, 0.01, 0.03, 0.1, 0.3]); ax.set_xticklabels(["−0.01", "0", "0.01", "0.03", "0.1", "0.3"])
        ax.xaxis.set_minor_locator(mticker.NullLocator())
        ax.set_ylabel("share of channels $\\leq J$")
    if not drawn:
        plt.close(fig)
        return "no usable J arrays"
    axs[1].set_xlabel("entropy deficit $J$ of a channel (bits)\naxis linear up to 0.01, logarithmic above")
    h = [Line2D([], [], color=ctx.color(m), lw=1.4, label=ctx.label(m, d)) for m, d in drawn]
    h.append(Patch(facecolor="#d9d8d2", lw=0, label=f"±2 s.d. of one estimate\n(s.d. {sd:g} bits)"))
    fig.legend(handles=h + ctx.dagger_handles(drawn), loc="outside upper center", ncol=2, handlelength=1.5)
    miss = [m for m in CDF_MODELS if m not in [e[0] for e in drawn]]
    if miss:
        ctx.note("F3: no per-channel file for " + ", ".join(miss))
    ctx.save(fig, "F3_J_cdf")


# ------------------------------------------------------------------------------------------------ F4 bound comparison
def fig_bounds(ctx, tag, name):
    b = sel(ctx.bounds, group="deeper")
    ents = ctx.entries(b)
    fmts = [f for f in FORMATS if any(fin(g(one(b, model=m, dataset=d, format=f, source="keys"), f"{tag}_pct_below")) for m, d in ents)]
    if not ents or not fmts:
        return f"bounds.csv has no {tag}_pct_* for the requested formats on {ctx.main}"
    nf, n = len(fmts), len(ents)
    H = 0.165 * n + 1.25
    fig, axs = plt.subplots(1, 2 * nf + 1, figsize=(W2, H), sharey=True, sharex=True, gridspec_kw={"width_ratios": [1] * nf + [0.06] + [1] * nf})
    axs[nf].axis("off")
    groups = []
    for si, (src, _, title) in enumerate(SOURCES):
        sub = axs[si * (nf + 1): si * (nf + 1) + nf]
        groups.append((sub, title))
        for ax, f in zip(sub, fmts):
            stored = {g(one(b, model=m, dataset=d, format=f, source=src), "stored_bits") for m, d in ents}
            stored = {v for v in stored if fin(v)}
            for i, (m, d) in enumerate(ents):
                r = one(b, model=m, dataset=d, format=f, source=src)
                lo, mid, hi = (g(r, f"{tag}_pct_{k}") for k in ("below", "between", "above"))
                if not (fin(lo) and fin(mid) and fin(hi)) or lo + mid + hi < 50:      # no channel with a benchmark
                    ax.text(50, i, "n/a", ha="center", va="center", fontsize=5.5, color=INK2)
                    continue
                c = ctx.color(m)
                kw = dict(height=0.66, edgecolor="white", linewidth=0.3, zorder=3)
                ax.barh(i, hi, left=lo + mid, color=tint(c, 0.80), **kw)
                ax.barh(i, mid, left=lo, color=tint(c, 0.45), **kw)
                ax.barh(i, lo, color=c, **kw)
                ax.text(97, i, f"{lo:.1f}", ha="right", va="center_baseline", fontsize=5.6, color="white" if lo + mid > 88 else INK, zorder=4)
            model_rows(ctx, ax, ents)
            ax.set_title(FMT_LABEL.get(f, f) + (f"\n{next(iter(stored)):g} bits stored" if len(stored) == 1 and tag == "stored" else ""),
                         fontsize=6.6, fontweight="normal", loc="center")
            ax.set_xlim(0, 100); ax.set_xticks([0, 50, 100])
            ax.set_xlabel("% of channels", fontsize=6.5)
            ax.grid(axis="x", visible=False)
    rate = "stored rate (metadata included)" if tag == "stored" else "entropy-coded rate plus metadata"
    h = [Patch(facecolor=INK2, lw=0, label=f"{rate} below the scalar Shannon lower bound (number in the bar: % of channels)"),
         Patch(facecolor=tint(INK2, 0.45), lw=0, label="between the two bounds"),
         Patch(facecolor=tint(INK2, 0.80), lw=0, label="above the scalar Gaussian bound")]
    fig.legend(handles=h + ctx.dagger_handles(ents), loc="outside lower center", ncol=2, handlelength=1.2)
    fig.get_layout_engine().set(rect=(0, 0, 1, 1 - 0.19 / H))    # strip at the top for the group headers
    fig.draw_without_rendering()
    for sub, title in groups:                                            # group headers over the keys / values panels
        x0, x1 = sub[0].get_position().x0, sub[-1].get_position().x1
        fig.text((x0 + x1) / 2, 1 - 0.04 / H, title, ha="center", va="top", fontsize=7.5, fontweight="bold")
        fig.add_artist(Line2D([x0, x1], [1 - 0.175 / H] * 2, color=NEUTRAL, lw=0.5, transform=fig.transFigure))
    ctx.save(fig, name)


# ------------------------------------------------------------------------------------------------ F5 memory
def fig_memory(ctx):
    b = sel(ctx.bounds, group="deeper", source="keys", format="int:8:32")
    ents = [(m, d) for m, d in ctx.entries(b) if fin(g(one(b, model=m, dataset=d), "stored_pct_below"))]
    if not ents:
        return f"bounds.csv has no keys / int:8:32 rows on {ctx.main}"
    n = len(ents)
    fig, axs = plt.subplots(1, 2, figsize=(W1, 0.2 * n + 1.2), sharey=True, gridspec_kw={"width_ratios": [1.15, 1]})
    ax, ax2 = axs
    vmax = 0.0
    for i, (m, d) in enumerate(ents):
        r, c = one(b, model=m, dataset=d), ctx.color(m)
        s, k = g(r, "stored_pct_below"), g(r, "stored_pct_below_block")
        ax.barh(i - 0.19, s, height=0.34, color=c, lw=0, zorder=3)
        ax.text(s, i - 0.19, f" {s:.1f}", ha="left", va="center_baseline", fontsize=5.6, color=INK, zorder=4)
        if fin(k):
            ax.barh(i + 0.19, k, height=0.34, facecolor="white", edgecolor=c, hatch="//////", lw=0.6, zorder=3)
            ax.text(k, i + 0.19, f" {k:.1f}", ha="left", va="center_baseline", fontsize=5.6, color=INK2, zorder=4)
        vmax = max(vmax, s, k if fin(k) else 0.0)
        a1, a0 = g(r, "below_ac1_p50"), g(r, "rest_ac1_p50")
        if fin(a1) and fin(a0):
            ax2.plot([a0, a1], [i, i], color=c, lw=0.9, zorder=3)
        if fin(a0):
            ax2.scatter([a0], [i], s=17, facecolor="white", edgecolor=c, linewidth=0.9, zorder=4)
        if fin(a1):
            ax2.scatter([a1], [i], s=19, facecolor=c, edgecolor="white", linewidth=0.4, zorder=5)
    for a in axs:
        model_rows(ctx, a, ents)
    ax.set_xlim(0, max(vmax, 1e-9) * 1.3)
    ax.set_xlabel("key channels with stored rate\nbelow the benchmark (%)")
    ax2.set_xlim(0, 1.0); ax2.set_xticks([0, 0.5, 1.0]); ax2.set_xticklabels(["0", "0.5", "1"])
    ax2.set_xlabel("median lag-1\nautocorrelation")
    h = [Patch(facecolor=INK2, lw=0, label="scalar lower bound"),
         Patch(facecolor="white", edgecolor=INK2, hatch="//////", lw=0.6, label="32-token block benchmark")] + ctx.dagger_handles(ents)
    h += [Line2D([], [], color=INK2, marker="o", ls="", markersize=3.8, label="channels below the scalar bound"),
          Line2D([], [], color=INK2, marker="o", ls="", markersize=3.6, markerfacecolor="white", markeredgewidth=0.9, label="all other channels")]
    fig.legend(handles=h, loc="outside upper center", ncol=2, handlelength=1.3)
    ctx.save(fig, "F5_memory")


# ------------------------------------------------------------------------------------------------ F6 autocorrelation
def median_ac(ctx, m, d, w, src):
    z = ctx.npz(m, d)
    if z is None or f"{w}_ac" not in z.files or "layer" not in z.files:
        return None
    ac, lay = np.asarray(z[f"{w}_ac"], np.float64), np.asarray(z["layer"])
    if ac.shape[0] != len(LAGS) or ac.shape[1] != len(lay):
        ctx.note(f"{m}/{d}: {w}_ac has shape {ac.shape}, expected {len(LAGS)} lags x {len(lay)} channels; left out of F6")
        return None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        med = np.nanmedian(np.where(np.isfinite(ac), ac, np.nan)[:, lay > 0], axis=1)
    r = one(ctx.source, model=m, dataset=d, source=src, group="deeper")
    for lag in (1, 8, 32, 128):                                         # the lag of each row is checked, not assumed
        ref = g(r, f"ac{lag}_p50")
        if fin(ref) and fin(med[LAGS.index(lag)]) and abs(med[LAGS.index(lag)] - ref) > 2e-4:
            ctx.note(f"{m}/{d} {src}: lag-{lag} median from npz ({med[LAGS.index(lag)]:.4f}) != source.csv ({ref:.4f}); left out of F6")
            return None
    return med


def fig_autocorr(ctx):
    ents = ctx.npz_entries()
    if not ents:
        return f"no per_channel npz on {ctx.main}"
    fig, axs = plt.subplots(2, 1, figsize=(W1, 4.1), sharex=True)
    drawn = []
    for ax, (src, w, title) in zip(axs, SOURCES):
        for m, d in ents:
            med = median_ac(ctx, m, d, w, src)
            if med is None:
                continue
            ok = np.isfinite(med)
            ax.plot(np.array(LAGS)[ok], med[ok], color=ctx.color(m), marker=ctx.marker(m), markeredgecolor="white", markeredgewidth=0.3, zorder=3)
            if (m, d) not in drawn:
                drawn.append((m, d))
        ax.set_title(title)
        ax.set_xscale("log", base=2)
        ax.set_xticks([1, 2, 4, 8, 16, 32, 64, 128]); ax.set_xticklabels(["1", "2", "4", "8", "16", "32", "64", "128"])
        ax.xaxis.set_minor_locator(mticker.NullLocator())
        ax.set_ylabel("median autocorrelation")
        ax.axhline(0, color=NEUTRAL, lw=0.6, zorder=2)
    if not drawn:
        plt.close(fig)
        return "no usable autocorrelation arrays"
    axs[1].set_xlabel("lag (tokens)")
    fig.legend(handles=model_handles(ctx, drawn) + ctx.dagger_handles(drawn), loc="outside lower center", ncol=3)
    ctx.save(fig, "F6_autocorrelation")


# ------------------------------------------------------------------------------------------------ F7 design effect
def fig_deff(ctx):
    s = sel(ctx.source, group="deeper")
    ents = [(m, d) for m, d in ctx.entries(s) if any(fin(g(one(s, model=m, dataset=d, source=src), "deff_p50")) for src, _, _ in SOURCES)]
    if not ents:
        return f"source.csv has no deff_p50 on {ctx.main}"
    n = len(ents)
    fig, ax = plt.subplots(figsize=(W1, 0.2 * n + 1.05))
    for i, (m, d) in enumerate(ents):
        c = ctx.color(m)
        for src, dy, filled in (("keys", -0.17, True), ("values", 0.17, False)):
            r = one(s, model=m, dataset=d, source=src)
            p5, p50, p95 = g(r, "deff_p5"), g(r, "deff_p50"), g(r, "deff_p95")
            if not fin(p50) or p50 <= 0:
                continue
            if fin(p5) and fin(p95) and p5 > 0:
                ax.plot([p5, p95], [i + dy, i + dy], color=c, lw=0.8, zorder=3, solid_capstyle="butt")
            ax.scatter([p50], [i + dy], marker="o" if filled else "s", s=19 if filled else 15, facecolor=c if filled else "white",
                       edgecolor="white" if filled else c, linewidth=0.4 if filled else 0.9, zorder=4)
    model_rows(ctx, ax, ents)
    plain_log(ax, "x")
    ax.xaxis.set_major_locator(mticker.LogLocator(base=10, subs=(1.0,), numticks=10))
    ax.axvline(1.0, color=INK, lw=0.7, zorder=2)
    ax.set_xlabel("design effect (variance of a sequence mean\nrelative to independent tokens)")
    h = [Line2D([], [], color=INK2, marker="o", ls="", markersize=3.8, label="keys, median over channels"),
         Line2D([], [], color=INK2, marker="s", ls="", markersize=3.5, markerfacecolor="white", markeredgewidth=0.9, label="values, median over channels"),
         Line2D([], [], color=INK2, lw=0.8, label="5th–95th percentile"),
         Line2D([], [], color=INK, marker="|", ls="", markersize=6, markeredgewidth=0.7, label="1 = independent tokens")]
    fig.legend(handles=h + ctx.dagger_handles(ents), loc="outside upper center", ncol=2, handlelength=1.3)
    ctx.save(fig, "F7_design_effect")


# ------------------------------------------------------------------------------------------------ F8 cross-channel structure
def fig_klt(ctx):
    col = "klt_gain_head_heldout_bits"
    c = [r for r in ctx.cross or [] if fin(r.get(col, NAN))]
    ents = ctx.entries(c)
    if not ents:
        return f"cross.csv has no {col} on {ctx.main}"
    fig, axs = plt.subplots(2, 1, figsize=(W1, 4.1), sharex=True)
    for ax, (src, _, title) in zip(axs, SOURCES):
        yall = []
        for m, d in ents:
            rows = sorted(sel(c, model=m, dataset=d, source=src), key=lambda r: r["layer"])
            if rows:
                ax.plot([r["layer"] for r in rows], [r[col] for r in rows], color=ctx.color(m), marker=ctx.marker(m), markersize=2.4,
                        markeredgecolor="white", markeredgewidth=0.2, lw=0.9, zorder=3)
                yall += [r[col] for r in rows]
        ax.set_title(title)
        ax.set_ylabel("held-out KLT gain\n(bits per number)")
        if use_log(yall):                                        # gains span more than a factor 5 and are all positive
            plain_log(ax, "y")
        else:
            ax.set_ylim(bottom=min(0.0, ax.get_ylim()[0]))
    axs[1].set_xlabel("layer")
    axs[1].xaxis.set_major_locator(mticker.MaxNLocator(integer=True, nbins=9))
    axs[1].set_xlim(left=0.3)
    fig.legend(handles=model_handles(ctx, ents) + ctx.dagger_handles(ents), loc="outside lower center", ncol=3)
    ctx.save(fig, "F8_klt_gain")


# ------------------------------------------------------------------------------------------------ tables
def tex_model(ctx, m, d=None):
    lab = tex_esc(MODELS[m][0] if m in MODELS else m)
    return lab + (r"$^\dagger$" if d is not None and d not in (ctx.main, "wikitext2_orig") else "")


def write_table(ctx, name, header, lines, foot=None):
    body = "\n".join("% " + h for h in header) + "\n" + "\n".join(lines) + "\n"
    if foot:
        body += foot + "\n"
    write_text(os.path.join(ctx.out, "tables", name), body)
    ctx.written.append("tables/" + name)
    print("wrote tables/" + name)


def dagger_foot(ctx, ents, ncol):
    st = sorted({d for m, d in ents if d not in (ctx.main, "wikitext2_orig")})
    return (r"\multicolumn{%d}{l}{\footnotesize $^\dagger$ on %s instead of %s.} \\" % (ncol, ", ".join(ctx.ds_label(d, True) for d in st), ctx.ds_label(ctx.main, True))) if st else None


def table_runs(ctx):
    if not ctx.runs_rows:
        return "runs.csv missing or empty"
    L = [r"\begin{tabular}{llrrrrr}", r"\toprule",
         r"Model & Dataset & Sequences & Tokens/seq. & Documents & Channels sampled / all & Tokens/s \\", r"\midrule"]
    first = True
    for m in ctx.order:
        rows = [ctx.runs[(m, d)] for d in ctx.ds_order if (m, d) in ctx.runs]
        if not rows:
            continue
        if not first:
            L.append(r"\addlinespace[2pt]")
        first = False
        for j, r in enumerate(rows):
            L.append(" & ".join([tex_model(ctx, m) if j == 0 else "", ctx.ds_label(r["dataset"], True), tex_int(r["n_seqs"]), tex_int(r["seq_len"]),
                                 tex_int(r["n_documents"]), tex_int(r["sampled_channels"]) + " / " + tex_int(r["channels_per_source"]),
                                 tex_int(r["tokens_per_s"])]) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    write_table(ctx, "T1_runs.tex", ["T1 run inventory. Source: runs.csv (n_seqs, seq_len, n_documents, sampled_channels / channels_per_source, tokens_per_s).",
                                     "Channels are per source (keys; the same columns are sampled for values). Needs booktabs."], L)


def table_J(ctx):
    s = sel(ctx.source, group="deeper")
    main_ds = dict(ctx.entries(s))
    ents = []
    for m in ctx.order:                                          # main dataset (or its stand-in), then the original configuration
        for d in ([main_ds[m]] if m in main_ds else []) + ["wikitext2_orig"]:
            if (m, d) not in ents and sel(s, model=m, dataset=d):
                ents.append((m, d))
    if not ents:
        return f"source.csv has no deeper-layer rows on {ctx.main} or wikitext2_orig"

    def cells(r):
        med, se = fx(1e3 * g(r, "J_vasicek_p50"), 2), fx(1e3 * g(r, "J_vasicek_p50_se"), 2)
        return [("--" if med is None else "$" + med + (r" \pm " + se if se else "") + "$"), tex_num(fx(1e3 * g(r, "J_vasicek_mean"), 1)),
                tex_num(fx(1e3 * g(r, "J_vasicek_p95"), 0)), tex_num(fx(1e3 * g(r, "J_hist_p50"), 2)), tex_int(g(r, "atomic_sampled"))]

    L = [r"\begin{tabular}{ll rrrrr rrrrr}", r"\toprule",
         r" & & \multicolumn{5}{c}{Keys} & \multicolumn{5}{c}{Values} \\", r"\cmidrule(lr){3-7}\cmidrule(lr){8-12}",
         r"Model & Dataset & median $\pm$ s.e. & mean & $p_{95}$ & hist. & atomic & median $\pm$ s.e. & mean & $p_{95}$ & hist. & atomic \\", r"\midrule"]
    prev = None
    for m, d in ents:
        if prev is not None and m != prev:
            L.append(r"\addlinespace[2pt]")
        L.append(" & ".join([tex_model(ctx, m, d) if m != prev else "", ctx.ds_label(d, True)] + cells(one(s, model=m, dataset=d, source="keys"))
                            + cells(one(s, model=m, dataset=d, source="values"))) + r" \\")
        prev = m
    L += [r"\bottomrule"]
    foot = dagger_foot(ctx, ents, 12)
    write_table(ctx, "T2_entropy_deficit.tex",
                ["T2 entropy deficit J in units of 10^-3 bits (millibits), deeper layers, last snapshot of each run. Source: source.csv, group=deeper.",
                 "Columns: J_vasicek_p50 +- J_vasicek_p50_se (delete-one-document-group jackknife), J_vasicek_mean, J_vasicek_p95, J_hist_p50 (histogram estimator, median),",
                 "atomic_sampled (sampled channels with < 90% distinct values; they are left out of the J summaries). Needs booktabs."],
                L, (foot + "\n" if foot else "") + r"\end{tabular}")


def table_bounds(ctx):
    b = sel(ctx.bounds, group="deeper")
    ents = ctx.entries(b)
    fmts = [f for f in FORMATS if any(one(b, model=m, dataset=d, format=f) for m, d in ents)]
    if not ents or not fmts:
        return f"bounds.csv has no rows for the requested formats on {ctx.main}"
    L = [r"\begin{tabular}{l rrr rrr}", r"\toprule", r" & \multicolumn{3}{c}{Keys (\% of channels)} & \multicolumn{3}{c}{Values (\% of channels)} \\",
         r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}", r"Model & below & between & above & below & between & above \\"]
    for f in fmts:
        stored = {g(r, "stored_bits") for r in sel(b, format=f) if (r["model"], r["dataset"]) in ents and fin(g(r, "stored_bits"))}
        L += [r"\midrule", r"\multicolumn{7}{l}{\texttt{%s}%s} \\" % (tex_esc(f), (", $%g$ bits stored per number" % next(iter(stored))) if len(stored) == 1 else ""),
              r"\addlinespace[1pt]"]
        for m, d in ents:
            c = [tex_model(ctx, m, d)]
            for src, _, _ in SOURCES:
                r = one(b, model=m, dataset=d, format=f, source=src)
                c += [tex_num(fx(g(r, f"stored_pct_{k}"), 1)) for k in ("below", "between", "above")]
            L.append(" & ".join(c) + r" \\")
    L += [r"\bottomrule"]
    foot = dagger_foot(ctx, ents, 7)
    write_table(ctx, "T3_bounds.tex",
                [f"T3 per-channel bound comparison, dataset {ctx.main}, deeper layers. Source: bounds.csv, group=deeper, columns stored_pct_below / _between / _above, stored_bits.",
                 "Rate of every channel = stored bits per number (metadata included). below = under the scalar Shannon lower bound max(R_G - max(J,0), 0);",
                 "above = over the scalar Gaussian bound R_G = 0.5 log2(var/D). Percentages are of the sampled channels that have a benchmark. Needs booktabs."],
                L, (foot + "\n" if foot else "") + r"\end{tabular}")


def table_time(ctx):
    s = sel(ctx.source, group="deeper")
    ents = ctx.entries(s)
    if not ents:
        return f"source.csv has no deeper-layer rows on {ctx.main}"
    L = [r"\begin{tabular}{l rrrr rrrr}", r"\toprule", r" & \multicolumn{4}{c}{Keys} & \multicolumn{4}{c}{Values} \\", r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}",
         r"Model & $\rho_1$ & $\rho_8$ & $\rho_{32}$ & design eff. & $\rho_1$ & $\rho_8$ & $\rho_{32}$ & design eff. \\", r"\midrule"]
    for m, d in ents:
        c = [tex_model(ctx, m, d)]
        for src, _, _ in SOURCES:
            r = one(s, model=m, dataset=d, source=src)
            c += [tex_num(fx(g(r, f"ac{k}_p50"), 3)) for k in (1, 8, 32)] + [tex_num(sig(g(r, "deff_p50"), 3))]
        L.append(" & ".join(c) + r" \\")
    L += [r"\bottomrule"]
    foot = dagger_foot(ctx, ents, 9)
    write_table(ctx, "T4_time_structure.tex",
                [f"T4 time structure, dataset {ctx.main}, deeper layers: medians over channels. Source: source.csv, group=deeper, columns ac1_p50, ac8_p50, ac32_p50, deff_p50.",
                 "rho_k = autocorrelation at lag k tokens; design effect = variance of a sequence mean relative to independent tokens. Needs booktabs."],
                L, (foot + "\n" if foot else "") + r"\end{tabular}")


# ------------------------------------------------------------------------------------------------ macros
def write_macros(ctx):
    main = ctx.main
    small_ds = main if ctx.a.no_standin else STANDIN[SMALL]
    L = ["% Headline numbers of the stream runs; generated by code/make_stream_figs.py from results/analysis/*.csv. Do not edit.",
         f"% 'Larger models' = every model except {SMALL}. Min/Max are over the larger models that have the run; the comment lists them (n=...).",
         f"% Dataset {main} for the larger models; {SMALL} on the dataset named in its comment. J in bits; layer group 'deeper' throughout.",
         r"% \textbf{??} marks a number that is not in the files yet."]
    names, used = set(), []

    def add(name, value, comment, raw=False):
        name = "Stream" + name
        assert name.isalpha() and name not in names, name
        names.add(name)
        if value is None:
            L.append(r"\newcommand{\%s}{\textbf{??}} %% MISSING (not in the files yet): %s" % (name, comment))
        else:
            L.append(r"\newcommand{\%s}{%s} %% %s" % (name, value if raw else r"\ensuremath{%s}" % value, comment))

    def collect(table, flt, value):
        """value(m, d) -> number.  Returns ({larger model: value}, (value, dataset) of the small model)."""
        big, small = {}, (None, None)
        for m, d in ctx.entries(table, **flt):
            v = value(m, d)
            if fin(v):
                if m == SMALL:
                    small = (v, d)
                else:
                    big[m] = v
        return big, small

    def emit(stem, what, src, big, small, fmt, lo=True):
        """src is 'column ... [dataset={ds}, ...]'; writes <stem>Min (optional), <stem>Max, <stem>Stories."""
        n = len(big)
        used.append(set(big))
        who = f"n={n} larger models: {', '.join(big)}" if n else "no larger model has this run"
        if lo:
            add(stem + "Min", fmt(min(big.values())) if n else None, f"{what}: minimum over the larger models{' (at ' + min(big, key=big.get) + ')' if n else ''}; {src.format(ds=main)}; {who}")
        add(stem + "Max", fmt(max(big.values())) if n else None, f"{what}: maximum over the larger models{' (at ' + max(big, key=big.get) + ')' if n else ''}; {src.format(ds=main)}; {who}")
        add(stem + "Stories", fmt(small[0]) if small[0] is not None else None, f"{what}: {SMALL}; {src.format(ds=small[1] or small_ds)}")

    conv = ctx.conv
    for src, _, S in SOURCES:
        flt = dict(source=src, group="deeper", estimator="vasicek")
        last = dict(flt, n_seqs=float(N_LAST))
        csrc = "column %s of convergence.csv [dataset={ds}, group=deeper, estimator=vasicek, source=" + src + ", n_seqs=%s]"

        def at(m, d, n, col="J_p50", flt=flt):
            return g(one(conv, model=m, dataset=d, n_seqs=float(n), **flt), col)

        def change(m, d, rel=False):
            a, b = at(m, d, N_FIRST), at(m, d, N_LAST)
            return (100 * abs(b - a) / abs(b) if rel else abs(b - a)) if fin(a) and fin(b) and b != 0 else NAN

        big, small = collect(conv, last, lambda m, d: at(m, d, N_LAST))
        emit(f"J{S}Median", f"median J of {src} at {N_LAST:,} sequences (bits)", csrc % ("J_p50", N_LAST), big, small, lambda v: fx(v, 4))
        big, small = collect(conv, last, change)
        emit(f"J{S}Change", f"|median J at {N_LAST:,} sequences - median J at {N_FIRST} sequences|, {src} (bits)", csrc % ("J_p50", f"{N_FIRST} and {N_LAST}"), big, small,
             lambda v: sig(v, 2), lo=False)
        big, small = collect(conv, last, lambda m, d: change(m, d, True))
        emit(f"J{S}RelChange", f"the same change in percent of the median at {N_LAST:,} sequences, {src}", csrc % ("J_p50", f"{N_FIRST} and {N_LAST}"), big, small,
             lambda v: fx(v, 1), lo=False)
        big, small = collect(conv, last, lambda m, d: at(m, d, N_LAST, "J_p50_se"))
        emit(f"J{S}JackSE", f"jackknife s.e. of the median J of {src} at {N_LAST:,} sequences (bits)", csrc % ("J_p50_se", N_LAST), big, small, lambda v: sig(v, 2), lo=False)
    bflt = dict(source="keys", group="deeper", format="int:8:32")
    bsrc = "column %s of bounds.csv [dataset={ds}, group=deeper, source=keys, format=int:8:32]"
    for stem, col, what in (("KeysBelowScalar", "stored_pct_below", "percent of key channels whose stored rate (9 bits, int:8:32) is below the scalar Shannon lower bound"),
                            ("KeysBelowBlock", "stored_pct_below_block", "percent of key channels whose stored rate (9 bits, int:8:32) is below the 32-token block benchmark")):
        big, small = collect(ctx.bounds, bflt, lambda m, d, col=col: g(one(ctx.bounds, model=m, dataset=d, **bflt), col))
        emit(stem, what, bsrc % col, big, small, lambda v: fx(v, 1))
    for src, _, S in SOURCES:
        sflt = dict(source=src, group="deeper")
        big, small = collect(ctx.source, sflt, lambda m, d, sflt=sflt: g(one(ctx.source, model=m, dataset=d, **sflt), "ac1_p50"))
        emit(f"LagOne{S}", f"median lag-1 autocorrelation over {src} channels", "column ac1_p50 of source.csv [dataset={ds}, group=deeper, source=" + src + "]", big, small,
             lambda v: fx(v, 2))
    larger = [m for m in ctx.order if m != SMALL]
    common = [m for m in larger if all(m in u for u in used)]
    add("NumLargeModels", str(len(common)), f"number of larger models behind every Min/Max above ({', '.join(common) or 'none'}); "
        f"not in the files yet: {', '.join(m for m in larger if m not in common) or 'none'}", raw=True)
    if any(u != set(common) for u in used):
        ctx.note("macros: the Min/Max ranges do not all cover the same models (see n=... in each comment of numbers_stream.tex)")
    write_text(os.path.join(ctx.out, "numbers_stream.tex"), "\n".join(L) + "\n")
    ctx.written.append("numbers_stream.tex")
    print(f"wrote numbers_stream.tex ({len(names)} macros)")


# ------------------------------------------------------------------------------------------------ README + summary
def write_readme(ctx, present, missing_main):
    A = "results/analysis/"
    st = f"`{SMALL}` uses `{STANDIN[SMALL]}` (marked †) when it has no `{ctx.main}` run" if not ctx.a.no_standin else "no stand-in datasets"
    L = ["# Stream figures, tables and macros (generated by `code/make_stream_figs.py`; re-run, do not edit)",
         "- Command (from `code/`): `python make_stream_figs.py --analysis ../results/analysis --out ../results/figures_stream`",
         f"- `F1_convergence_<dataset>`: median J (deeper layers) vs sequences in the sample; Vasicek solid, histogram dashed, bars = jackknife s.e.; filled = every position, open/shaded = random subset. From `{A}convergence.csv` (+ `runs.csv` seq_len).",
         f"- `F2_text_sources`: median J per model and dataset (marker shape = dataset, hollow diamond = original 48 x 256 WikiText-2), keys | values. From `{A}source.csv` (J_vasicek_p50, _se).",
         f"- `F3_J_cdf`: empirical CDF of per-channel J (Vasicek, last snapshot, deeper layers, atomic channels excluded); band = ±2 x {ctx.a.est_sd:g} bits (`--est-sd`, from the estimator validation). From `{A}per_channel/*.npz`.",
         f"- `F4_bounds_stored`, `F4b_bounds_entropy_meta`: % of channels below the scalar Shannon lower bound / between / above the scalar Gaussian bound, three formats, keys | values. From `{A}bounds.csv` (stored_pct_*, entropy_meta_pct_*).",
         f"- `F5_memory`: keys, int:8:32: % below the scalar lower bound vs % below the 32-token block benchmark; lag-1 autocorrelation of below-bound channels vs the rest. From `{A}bounds.csv` (stored_pct_below, stored_pct_below_block, below_ac1_p50, rest_ac1_p50).",
         f"- `F6_autocorrelation`: median autocorrelation over deeper-layer channels vs lag. From `{A}per_channel/*.npz` (K_ac, V_ac; lags checked against `source.csv`).",
         f"- `F7_design_effect`: median design effect (line: 5th-95th percentile of channels), keys and values. From `{A}source.csv` (deff_p5, deff_p50, deff_p95).",
         f"- `F8_klt_gain`: held-out KLT gain within a head (bits per number) vs layer. From `{A}cross.csv` (klt_gain_head_heldout_bits).",
         f"- `tables/T1_runs.tex` (`runs.csv`), `tables/T2_entropy_deficit.tex` (`source.csv`; J in 10^-3 bits), `tables/T3_bounds.tex` (`bounds.csv`, stored rate), `tables/T4_time_structure.tex` (`source.csv`): booktabs `tabular` fragments, no float or caption.",
         f"- `numbers_stream.tex`: `\\Stream...` macros; each line's comment names the CSV column and filter; `\\textbf{{??}}` = not in the files yet; `\\StreamNumLargeModels` = models behind the ranges.",
         f"- Conventions: main dataset `{ctx.main}`, layer group `deeper`; {st}; figures are 3.4 in or 7.0 in wide, PDF (vector) + PNG (200 dpi); colour = model everywhere.",
         f"- Runs present at the last build: {present}.",
         f"- Not available at the last build (left out everywhere): {missing_main}."]
    assert len(L) <= 15
    write_text(os.path.join(ctx.out, "README.md"), "\n".join(L) + "\n")
    ctx.written.append("README.md")
    print("wrote README.md")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--analysis", required=True, help="directory written by analyze_stream.py")
    ap.add_argument("--out", required=True, help="output directory for figures, tables/, numbers_stream.tex, README.md")
    ap.add_argument("--dataset", default="c4", help="main dataset of the per-model figures and tables (default c4)")
    ap.add_argument("--est-sd", type=float, default=0.0008, help="s.d. of the J estimate of one channel (bits) shaded in F3; from the validation study")
    ap.add_argument("--no-standin", action="store_true", help="do not show stories260k on its TinyStories stream in place of the main dataset")
    a = ap.parse_args()
    ctx = Ctx(a)
    os.makedirs(os.path.join(a.out, "tables"), exist_ok=True)
    for name, t in (("runs", ctx.runs_rows), ("source", ctx.source), ("convergence", ctx.conv), ("bounds", ctx.bounds), ("cross", ctx.cross)):
        print(f"{name}.csv: " + ("MISSING" if t is None else f"{len(t)} rows"))
    if ctx.unknown:
        print("model tags without a fixed colour (drawn grey, listed last):", ", ".join(ctx.unknown))

    conv_ds = [d for d in ctx.ds_order if sel(ctx.conv, dataset=d)]
    jobs = [(f"F1_convergence_{d}", lambda d=d: fig_convergence(ctx, d)) for d in ([ctx.main] + [d for d in conv_ds if d != ctx.main])]
    jobs += [("F2_text_sources", lambda: fig_sources(ctx)), ("F3_J_cdf", lambda: fig_cdf(ctx)),
             ("F4_bounds_stored", lambda: fig_bounds(ctx, "stored", "F4_bounds_stored")),
             ("F4b_bounds_entropy_meta", lambda: fig_bounds(ctx, "entropy_meta", "F4b_bounds_entropy_meta")),
             ("F5_memory", lambda: fig_memory(ctx)), ("F6_autocorrelation", lambda: fig_autocorr(ctx)), ("F7_design_effect", lambda: fig_deff(ctx)),
             ("F8_klt_gain", lambda: fig_klt(ctx)), ("T1_runs", lambda: table_runs(ctx)), ("T2_entropy_deficit", lambda: table_J(ctx)),
             ("T3_bounds", lambda: table_bounds(ctx)), ("T4_time_structure", lambda: table_time(ctx)), ("numbers_stream", lambda: write_macros(ctx))]
    for name, fn in jobs:
        try:
            why = fn()
            if why:
                ctx.skipped.append((name, why))
                if not (name.startswith("F1_") and name != f"F1_convergence_{ctx.main}"):
                    print(f"skipped {name}: {why}")
        except Exception:
            plt.close("all")
            ctx.failed.append(name)
            print(f"!!! {name} failed:\n{traceback.format_exc()}", flush=True)

    # ---- what was there, what was not
    have = sorted(ctx.runs) if ctx.runs else sorted({(r["model"], r["dataset"]) for r in ctx.source or []})
    by_model = {m: [d for d in ctx.ds_order if (m, d) in have] for m in ctx.order}
    present = "; ".join(f"{m}: {', '.join(ds)}" for m, ds in by_model.items() if ds) or "none"
    no_run = [m for m in ctx.order if not by_model[m]]
    no_main = [m for m in ctx.order if by_model[m] and ctx.main not in by_model[m] and not (m in STANDIN and STANDIN[m] in by_model[m] and not a.no_standin)]
    no_ds = [d for d in DATASETS if not any(d == x[1] for x in have)]
    missing = (f"models without any run: {', '.join(no_run) or 'none'}; models without a {ctx.main} run: {', '.join(no_main) or 'none'}; "
               f"datasets without any run: {', '.join(no_ds) or 'none'}")
    try:
        write_readme(ctx, present, missing)
    except Exception:
        ctx.failed.append("README")
        print(f"!!! README failed:\n{traceback.format_exc()}", flush=True)
    print("\n== runs present ==")
    for m, ds in by_model.items():
        if ds:
            print(f"  {m:13s} {', '.join(ds)}")
    print("== missing (left out) ==")
    print("  models without any run:        ", ", ".join(no_run) or "none")
    print(f"  models without a {ctx.main} run:" + " " * max(1, 14 - len(ctx.main)), ", ".join(no_main) or "none")
    print("  datasets without any run:      ", ", ".join(no_ds) or "none")
    sk = [f"{n} ({w})" for n, w in ctx.skipped if not (n.startswith("F1_") and n != f"F1_convergence_{ctx.main}")]
    print("== outputs ==")
    print(f"  {len(ctx.written)} files in {a.out}")
    print("  skipped:", "; ".join(sk) or "none")
    print("  failed: ", ", ".join(ctx.failed) or "none")
    return 1 if ctx.failed else 0


if __name__ == "__main__":
    sys.exit(main())
