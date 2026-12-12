#!/usr/bin/env python3
"""
Figures, LaTeX tables and LaTeX number macros for the predictive-divergence experiments (pred_stream.py runs, tables
written by analyze_pred.py). Safe to re-run while runs arrive: everything is built from whatever models / runs are in
the tables; what is missing is skipped and listed on stdout and in the README.

    python make_pred_figs.py --analysis ../results/analysis_pred --out ../results/figures_pred [--main fineweb_2k]

Reads   <analysis>/oneshot.csv, slopes.csv, context.csv, keys_values.csv, kept.csv, gen.csv, precision.csv, curves.npz
Writes  <out>/P*.pdf + P*.png (200 dpi), <out>/tables/T*.tex (booktabs fragments), <out>/numbers_pred.tex, <out>/README.md

Conventions (the columns are defined in the docstring of analyze_pred.py, the experiment in pred_stream.py)
  * Every number comes from the files above. Nothing is interpolated or extrapolated; a quantity that cannot be read is
    left out of figures / tables, and its macro is written as \\textbf{??} with a "MISSING" comment.
  * "cut" = context length (cached tokens). Reference cut = --cut (512). "Longest cut" = the largest cut of each model
    in the run: it differs between models (context windows: e.g. 1,022 for GPT-2, 2,046 for TinyLlama, 2,048 otherwise).
    Wherever models are shown at different cuts, the cut is written next to the model.
  * Bars / brackets are the 95% bootstrap intervals over sequences from the CSVs. For runs on wikitext2 and pg19
    (wikitext2_2k, pg19_long) the resampled windows share documents: those intervals are too narrow and are labelled so.
  * Inference precision (P8): run prec_cmp; when precision.csv has no such run, the main run's rows are used instead.
  * One fixed colour + marker per model, read from make_stream_figs.py (MODELS; legends ordered by parameter count as
    there) when that file is next to this script, otherwise from FALLBACK_MODELS below. Unknown model tags: grey, last.
  * KL by position (P6b) is averaged in logarithmic position bins (3 per octave) over positions >= 1.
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

import argparse, ast, csv, math, re, sys, textwrap, traceback
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
try:                                             # the project's style: ink colours, recessive axes
    import figstyle as _fs
    INK, INK2, GRID, NEUTRAL = _fs.INK, _fs.INK2, _fs.GRID, _fs.NEUTRAL
except Exception:                                # clean equivalent when figstyle.py is not next to this script
    import matplotlib
    matplotlib.use("Agg")
    INK, INK2, GRID, NEUTRAL = "#0b0b0b", "#52514e", "#e4e3de", "#8a897f"
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.lines import Line2D

# paper sizes as in make_stream_figs.py: white background, exact column widths, small but readable type, TrueType fonts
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
    "xtick.minor.visible": False, "ytick.minor.visible": False, "mathtext.default": "regular",
})
W1, W2 = 3.4, 7.0                                # single / double column width (inches)

# used only when make_stream_figs.py is not next to this script: (tag, label, colour, marker), legend order as listed
FALLBACK_MODELS = [
    ("stories260k", "stories260K", "#52514e", "X"), ("smol135m", "SmolLM2-135M", "#63cfa6", "o"),
    ("smol360m", "SmolLM2-360M", "#1baf7a", "s"), ("smol17b", "SmolLM2-1.7B", "#0a6b48", "^"),
    ("tinyllama11b", "TinyLlama-1.1B", "#d55181", "v"), ("qwen05b", "Qwen2.5-0.5B", "#86b6ef", "o"),
    ("qwen15b", "Qwen2.5-1.5B", "#2a78d6", "s"), ("qwen7b", "Qwen2.5-7B", "#104281", "^"),
    ("mistral7b", "Mistral-7B", "#6250d6", "P"), ("gpt2", "GPT-2", "#f0a37a", "o"), ("gpt2medium", "GPT-2 medium", "#eb6834", "s"),
    ("gpt2large", "GPT-2 large", "#b0441a", "^"), ("gpt2xl", "GPT-2 XL", "#74290b", "D"),
]
DATASETS = {"fineweb_edu": "FineWeb-Edu", "wikitext2": "WikiText-2", "pg19": "PG-19", "c4": "C4"}
NARROW_DATASETS, NARROW_RUNS = {"wikitext2", "pg19"}, {"wikitext2_2k", "pg19_long"}   # windows share documents
NARROW = "intervals too narrow: the resampled windows share documents"
SECOND_RUN, LONG_RUN, PREC_RUN, PREC_DTYPE_RUNS = "wikitext2_2k", "pg19_long", "prec_cmp", ("prec_bfloat16", "prec_float16")
FMT_LABEL = {"int:8:32": "int:8:32", "int:4:32": "int:4:32", "fp16": "fp16", "pow2:8:8:per_token": "pow2:8:8 (FPGA)",
             "pow2:4:8:per_token": "pow2:4:8 (FPGA, 4-bit)", "int:8:32:per_token": "int:8:32 per token", "int:4:32:per_token": "int:4:32 per token"}
FPGA = "pow2:8:8:per_token"
CTX_FORMATS = ("int:8:32", "int:4:32", "fp16", FPGA)                          # P4, T3
KEPT_FORMATS = (FPGA, "int:8:32:per_token")                                   # P6a, T4
POS_FAMILIES = ((FPGA, "pow2:4:8:per_token", "pow2 (FPGA) formats"), ("int:8:32:per_token", "int:4:32:per_token", "int per-token formats"))   # P6b
GEN_FORMATS = (FPGA, "pow2:4:8:per_token")                                    # P7, T5
REP_MODELS = ("smol360m", "gpt2", "qwen05b", "mistral7b", "qwen7b", "tinyllama11b", "qwen15b", "smol135m", "smol17b", "gpt2medium", "gpt2large", "gpt2xl", "stories260k")
METRICS = (("kl", -2.0, "KL divergence", "mean KL(reference ‖ compressed) (bits)"), ("tv", -1.0, "Total variation", "mean total variation"))
STR_COLS = {"model", "run", "dataset", "dtype", "config", "metric", "format", "other_dtype"}
BOOL_COLS = {"predicted_in_interval", "zero_in_interval"}
WORDS = {1: "One", 2: "Two", 4: "Four", 8: "Eight"}
NAN = float("nan")


def load_models():
    """-> ({tag: (label, colour, marker)} in legend order, where it came from)"""
    p = os.path.join(HERE, "make_stream_figs.py")
    if os.path.exists(p):
        try:                                     # read the literal without running the companion script
            with open(p) as f:
                tree = ast.parse(f.read())
            for node in tree.body:
                if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "MODELS" for t in node.targets):
                    M = ast.literal_eval(node.value)
                    order = sorted(M, key=lambda m: float(M[m][1]))          # as there: by nominal parameter count
                    return {m: (str(M[m][0]), str(M[m][2]), str(M[m][3])) for m in order}, "make_stream_figs.py (MODELS)"
            print("note: no MODELS table in make_stream_figs.py; using the built-in model colours")
        except Exception as e:
            print(f"note: cannot read MODELS from make_stream_figs.py ({type(e).__name__}: {e}); using the built-in model colours")
    return {t: (l, c, k) for t, l, c, k in FALLBACK_MODELS}, "built-in table (make_stream_figs.py not found)"


MODELS, MODELS_FROM = load_models()


# ------------------------------------------------------------------------------------------------ small helpers
def fin(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def read_csv(path):
    """-> list of dicts (numbers as float, empty cells as nan, True/False as bool), or None when the file is missing."""
    if not os.path.exists(path):
        return None
    rows = []
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            d = {}
            for k, v in r.items():
                if k is None:
                    continue
                if k in STR_COLS:
                    d[k] = v or ""
                elif k in BOOL_COLS:
                    d[k] = {"True": True, "False": False}.get(v)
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


def pos(vals):
    return [float(v) for v in vals if fin(float(v)) and v > 0]


def sig(x, n=2):
    """plain decimal string with n significant digits (no exponent)."""
    if not fin(x):
        return None
    if x == 0:
        return "0"
    return f"{x:.{max(n - 1 - int(math.floor(math.log10(abs(x)))), 0)}f}"


def fx(x, nd):
    if not fin(x):
        return None
    s = f"{x:.{nd}f}"
    return s.lstrip("-") if float(s) == 0 else s


def sci_parts(x, nd):
    e = int(math.floor(math.log10(abs(x))))
    m = round(x / 10.0 ** e, nd)
    if abs(m) >= 10:
        m, e = m / 10, e + 1
    return m, e


def tex_sci(x, nd=1):
    """m x 10^e (LaTeX math, no dollars)."""
    if not fin(x):
        return None
    if x == 0:
        return "0"
    m, e = sci_parts(x, nd)
    return f"{m:.{nd}f}" + (f"\\times10^{{{e}}}" if e else "")


def tex_sci_ci(x, lo, hi, nd=2):
    """mean [lo, hi] x 10^e with the exponent of the mean for all three."""
    if not fin(x) or x == 0:
        return None
    m, e = sci_parts(x, nd)
    s = f"{m:.{nd}f}"
    if fin(lo) and fin(hi):
        s += f"\\,[{lo / 10.0 ** e:.{nd}f},\\,{hi / 10.0 ** e:.{nd}f}]"
    return s + (f"\\times10^{{{e}}}" if e else "")


def tex_ci(x, lo, hi, f):
    """x [lo, hi] with the formatter f for each number."""
    if not fin(x):
        return None
    return f(x) + (f"\\,[{f(lo)},\\,{f(hi)}]" if fin(lo) and fin(hi) else "")


def tex_num(s):
    return "--" if s is None else "$" + s + "$"


def tex_int(x):
    return "--" if not fin(x) else "$" + f"{int(round(x)):,}".replace(",", "{,}") + "$"


def tex_esc(s):
    for a, b in (("\\", r"\textbackslash{}"), ("_", r"\_"), ("%", r"\%"), ("&", r"\&"), ("#", r"\#")):
        s = s.replace(a, b)
    return s


def tex_fmt(c):
    return r"\texttt{" + tex_esc(c) + "}"


def write_text(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".tmp", "w") as f:
        f.write(text)
    os.replace(path + ".tmp", path)


class Ctx:
    def __init__(self, a):
        self.a, self.main, self.out, self.cut = a, a.main, a.out, int(a.cut)
        A = a.analysis
        self.tables = {}
        for name in ("oneshot", "slopes", "context", "keys_values", "kept", "gen", "precision"):
            try:
                self.tables[name] = read_csv(os.path.join(A, name + ".csv"))
            except Exception as e:                   # e.g. a file that is being rewritten right now
                print(f"!!! cannot read {name}.csv ({type(e).__name__}: {e}); treated as missing")
                self.tables[name] = None
        t = self.tables
        self.one_rows, self.slopes, self.context, self.kv, self.kept, self.gen, self.prec = (t[k] for k in ("oneshot", "slopes", "context", "keys_values", "kept", "gen", "precision"))
        self.curves, self.curves_why = None, "curves.npz missing"
        p = os.path.join(A, "curves.npz")
        if os.path.exists(p):
            try:
                z = np.load(p)
                self.curves = {k: np.asarray(z[k], float) for k in z.files}
            except Exception as e:                   # e.g. a file that is being rewritten right now
                self.curves_why = f"curves.npz cannot be read ({type(e).__name__})"
                print(f"!!! cannot read curves.npz ({type(e).__name__}: {e}); treated as missing")
        self.idx = {(r["model"], r["run"], int(r["cut"]), r["config"]): r for r in self.one_rows or [] if fin(r.get("cut"))}
        seen = []
        for rows in t.values():
            for r in rows or []:
                if r.get("model") and r["model"] not in seen:
                    seen.append(r["model"])
        for k in self.curves or {}:
            if k.split("|")[0] not in seen:
                seen.append(k.split("|")[0])
        self.unknown = [m for m in seen if m not in MODELS]
        self.order = list(MODELS) + self.unknown
        self.seen = [m for m in self.order if m in seen]
        self.written, self.skipped, self.failed, self.notes = [], [], [], []
        self.prec_run_used = None

    # ---- identity
    def color(self, m):
        return MODELS[m][1] if m in MODELS else NEUTRAL

    def marker(self, m):
        return MODELS[m][2] if m in MODELS else "*"

    def label(self, m):
        return MODELS[m][0] if m in MODELS else m

    def ordered(self, models):
        s = set(models)
        return [m for m in self.order if m in s]

    def note(self, s):
        if s not in self.notes:
            self.notes.append(s)
            print("  note:", s)

    # ---- one-time table
    def o(self, m, run, cut, cfg):
        return self.idx.get((m, run, int(cut), cfg)) if cut is not None else None

    def val(self, m, run, cut, cfg, col):
        return g(self.o(m, run, cut, cfg), col)

    def run_models(self, run):
        return self.ordered({k[0] for k in self.idx if k[1] == run})

    def cuts(self, m, run):
        return sorted({k[2] for k in self.idx if k[0] == m and k[1] == run})

    def long_cut(self, m, run):
        c = self.cuts(m, run)
        return c[-1] if c else None

    def runs(self):
        """every run name in any table, with the models that have it."""
        out = {}
        for rows in self.tables.values():
            for r in rows or []:
                if r.get("run"):
                    out.setdefault(r["run"], set()).add(r["model"])
        return {k: self.ordered(v) for k, v in out.items()}

    def dataset(self, run):
        for rows in self.tables.values():
            for r in rows or []:
                if r.get("run") == run and r.get("dataset"):
                    return r["dataset"]
        return ""

    def ds_label(self, run, tex=False):
        d = self.dataset(run)
        lab = DATASETS.get(d, d or run)
        return tex_esc(lab) if tex else lab

    def narrow(self, run):
        return run in NARROW_RUNS or self.dataset(run) in NARROW_DATASETS

    def cut_labels(self, cut_of):
        """legend labels (the cut is appended where it differs from the largest) and a one-line note."""
        top = max(cut_of.values())
        lab = {m: self.label(m) + ("" if c == top else f" ({c:,})") for m, c in cut_of.items()}
        if all(c == top for c in cut_of.values()):
            return lab, f"context length {top:,} tokens"
        return lab, f"context length {top:,} tokens unless given in brackets after the model"

    def suffix(self, run):
        return "" if run == self.main else "_" + run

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


# ------------------------------------------------------------------------------------------------ drawing helpers
def mplot(ax, ctx, m, x, y, line=True, hollow=False, ms=3.4, lw=1.0, zorder=4, **kw):
    col = ctx.color(m)
    ax.plot(x, y, color=col, marker=ctx.marker(m), ls="-" if line else "", lw=lw, markersize=ms, markerfacecolor="white" if hollow else col,
            markeredgecolor=col if hollow else "white", markeredgewidth=0.8 if hollow else 0.3, zorder=zorder, **kw)


def ebar(ax, x, lo, hi, color, horizontal=False, lw=0.7, zorder=3):
    """interval bars exactly from lo to hi (no caps)."""
    x, lo, hi = (np.atleast_1d(np.asarray(v, float)) for v in (x, lo, hi))
    ok = np.isfinite(x) & np.isfinite(lo) & np.isfinite(hi)
    if ok.any():
        (ax.hlines if horizontal else ax.vlines)(x[ok], lo[ok], hi[ok], color=color, lw=lw, zorder=zorder)


def model_handles(ctx, models, labels=None, line=True):
    return [Line2D([], [], color=ctx.color(m), marker=ctx.marker(m), ls="-" if line else "", lw=1.0, markersize=3.6, markeredgecolor="white",
                   markeredgewidth=0.3, label=(labels or {}).get(m, ctx.label(m))) for m in models]


def ci_handle(horizontal=False, text="95% bootstrap interval"):
    return Line2D([], [], color=INK2, marker="_" if horizontal else "|", ls="", markersize=6, markeredgewidth=0.7, label=text)


def ref_handle(text, color=INK2):
    return Line2D([], [], color=color, ls=(0, (3, 2)), lw=0.8, label=text)


def blank():
    return Line2D([], [], ls="", label=" ")


def model_rows(ctx, ax, models, labels=None, show=True):
    """models as rows (first on top), light alternating bands instead of horizontal grid lines."""
    n = len(models)
    ax.set_yticks(range(n))
    if show:
        ax.set_yticklabels([(labels or {}).get(m, ctx.label(m)) for m in models])
    ax.set_ylim(n - 0.5, -0.5)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="y", visible=False)
    for i in range(0, n, 2):
        ax.axhspan(i - 0.5, i + 0.5, color="#f5f5f3", lw=0, zorder=0)


def foot(fig, lines):
    """small notes under the figure (reserves a strip at the bottom)."""
    w, h = fig.get_size_inches()
    lines = [t for s in lines if s for t in textwrap.wrap(s, int(w * 21.5))]
    if not lines:
        return
    s = 0.05 + 0.1 * len(lines)                  # inches
    fig.get_layout_engine().set(rect=(0, s / h, 1, 1 - s / h))
    fig.text(0.008, 0.03 / h, "\n".join(lines), ha="left", va="bottom", fontsize=5.8, color=INK2, linespacing=1.25)
    leg = getattr(fig, "_legend_below", None)
    if leg is not None:                          # an "outside lower" legend is anchored to the figure, not to the layout rectangle
        leg.borderaxespad = 0.5 + s * 72 / leg.prop.get_size_in_points()


def log_limits(vals, pad=0.06):
    v = pos(vals)
    lo, hi = min(v), max(v)
    f = max((hi / lo) ** pad, 1.12)
    return lo / f, hi * f


def pow_tick(v, _=None):
    if not v > 0:
        return ""
    e = int(math.floor(math.log10(v) + 1e-9))
    m = int(round(v / 10.0 ** e))
    return f"$10^{{{e}}}$" if m == 1 else f"${m}{{\\times}}10^{{{e}}}$"


def log_axis(ax, which, lim, plain=False, snap=False):
    """log10 axis: decade ticks, or 1-2-5 ticks when fewer than two (plain numbers: three) decades are inside the limits
    (snap: widen the limits to the enclosing decades instead)."""
    lo, hi = lim
    if snap and math.floor(math.log10(hi) + 1e-9) - math.ceil(math.log10(lo) - 1e-9) + 1 < 2:
        lo, hi = 10.0 ** math.floor(math.log10(lo) + 1e-9) / 1.25, 10.0 ** math.ceil(math.log10(hi) - 1e-9) * 1.25
    (ax.set_xscale if which == "x" else ax.set_yscale)("log")
    (ax.set_xlim if which == "x" else ax.set_ylim)(lo, hi)
    axis = ax.xaxis if which == "x" else ax.yaxis
    ndec = math.floor(math.log10(hi) + 1e-9) - math.ceil(math.log10(lo) - 1e-9) + 1
    dense = ndec < (3 if plain else 2)
    axis.set_major_locator(mticker.LogLocator(base=10, subs=(1.0, 2.0, 5.0) if dense else (1.0,), numticks=20))
    axis.set_major_formatter(mticker.FuncFormatter((lambda v, _: f"{v:g}") if plain else pow_tick))
    axis.set_minor_locator(mticker.NullLocator())


def log2_axis(ax, lim, which="y"):
    """log2 axis with ticks 2^k."""
    lo, hi = lim
    (ax.set_xscale if which == "x" else ax.set_yscale)("log", base=2)
    k0, k1 = math.ceil(math.log2(lo) - 1e-9), math.floor(math.log2(hi) + 1e-9)
    step = 1 if k1 - k0 <= 9 else 2 if k1 - k0 <= 20 else 4
    ks = [k for k in range(k0, k1 + 1) if k % step == 0]
    axis = ax.xaxis if which == "x" else ax.yaxis
    axis.set_major_locator(mticker.FixedLocator([2.0 ** k for k in ks]))
    axis.set_major_formatter(mticker.FixedFormatter([f"$2^{{{k}}}$" for k in ks]))
    axis.set_minor_locator(mticker.NullLocator())
    (ax.set_xlim if which == "x" else ax.set_ylim)(lo, hi)


def cut_axis(ax, cuts, sparse=False):
    """log2 x axis for context lengths: ticks at the powers of two that span the cuts, plain numbers
    (sparse: with five or more ticks only every other one is labelled, the last one always)."""
    k0, k1 = round(math.log2(min(cuts))), round(math.log2(max(cuts)))
    ax.set_xscale("log", base=2)
    skip = sparse and k1 - k0 >= 4
    ax.xaxis.set_major_locator(mticker.FixedLocator([2.0 ** k for k in range(k0, k1 + 1)]))
    ax.xaxis.set_major_formatter(mticker.FixedFormatter([f"{2 ** k:,}" if not skip or (k1 - k) % 2 == 0 else "" for k in range(k0, k1 + 1)]))
    ax.xaxis.set_minor_locator(mticker.NullLocator())
    ax.set_xlim(min(min(cuts), 2.0 ** k0) / 2 ** 0.28, max(max(cuts), 2.0 ** k1) * 2 ** 0.28)
    ax.grid(axis="x", visible=False)


def dodge(i, n, width=0.72, cap=0.1):
    return (i - (n - 1) / 2) * min(width / max(n, 1), cap)


def ncol_for(n, most=7):
    """columns of a legend with n entries in as few rows as possible, rows of equal length."""
    return math.ceil(n / math.ceil(n / most))


def rows_height(n, legend_rows=1, foot_lines=1, xlabel_lines=1):
    """height (in) of a figure with n model rows, a title, an x label, a legend below and a note."""
    return 0.19 * n + 0.62 + 0.13 * xlabel_lines + 0.13 * legend_rows + 0.12 * foot_lines


def legend_below(fig, handles, ncol=3):
    fig._legend_below = fig.legend(handles=handles, loc="outside lower center", ncol=ncol, handlelength=1.6)


# ------------------------------------------------------------------------------------------------ P1 precision scaling
def fig_bits(ctx, run, mode):
    cut_of = {}
    for m in ctx.run_models(run):
        c = ctx.cut if mode == "ref" else ctx.long_cut(m, run)
        if c is not None and sum(ctx.val(m, run, c, f"int:{b}:32", "kl_mean") > 0 for b in range(1, 9)) >= 2:
            cut_of[m] = c
    if not cut_of:
        return f"no int:b:32 rows for run {run}" + (f" at cut {ctx.cut}" if mode == "ref" else "")
    labels, cut_note = ctx.cut_labels(cut_of)
    fig, axs = plt.subplots(1, 2, figsize=(W2, 2.75))
    guide = False
    for ax, (met, pred, title, ylab) in zip(axs, METRICS):
        allv, y8 = [], []
        for m, c in cut_of.items():
            rows = [(b, ctx.o(m, run, c, f"int:{b}:32")) for b in range(1, 9)]
            rows = [(b, r) for b, r in rows if g(r, met + "_mean") > 0]
            x = np.array([b for b, _ in rows], float)
            y, lo, hi = (np.array([g(r, met + s) for _, r in rows]) for s in ("_mean", "_lo", "_hi"))
            ebar(ax, x, lo, hi, ctx.color(m))
            mplot(ax, ctx, m, x, y)
            allv += list(y) + list(lo) + list(hi)
            y8 += [v for b, v in zip(x, y) if b == 8]
        if y8:                                   # guide of the predicted slope through the geometric mean at b = 8
            gm = float(np.exp(np.mean(np.log(y8))))
            xs = np.array([1.0, 8.0])
            ax.plot(xs, gm * 2.0 ** (pred * (xs - 8)), color=INK2, lw=1.1, ls=(0, (4, 2)), zorder=6,
                    path_effects=[pe.Stroke(linewidth=2.3, foreground="white"), pe.Normal()])      # stays visible on top of the model lines
            allv += list(gm * 2.0 ** (pred * (xs - 8)))
            guide = True
        log2_axis(ax, log_limits(allv, 0.03))
        ax.set_xticks(range(1, 9))
        ax.set_xlim(0.6, 8.4)
        ax.set_xlabel("payload bits $b$ of int:$b$:32 ($b$ + 1 bits stored)")
        ax.set_ylabel(ylab)
        ax.set_title(title)
        ax.grid(axis="x", visible=False)
    h = model_handles(ctx, cut_of, labels) + [blank(), ci_handle()]
    if guide:
        h.append(Line2D([], [], color=INK2, lw=1.1, ls=(0, (4, 2)), label="predicted slope through the\ngeometric mean at $b$ = 8:\n−2 (KL), −1 (TV)"))
    fig.legend(handles=h, loc="outside right center")
    foot(fig, [f"{ctx.ds_label(run)}; {cut_note}", NARROW if ctx.narrow(run) else None])
    ctx.save(fig, (f"P1_bits_cut{ctx.cut}" if mode == "ref" else "P1_bits_longest") + ctx.suffix(run))


# ------------------------------------------------------------------------------------------------ P2 fitted slopes
def fig_slopes(ctx, run):
    rows = [r for r in ctx.slopes or [] if r["run"] == run and r["cut"] == ctx.cut and (r["bits_from"], r["bits_to"]) in ((4, 8), (1, 8)) and fin(r["slope"])]
    models = ctx.ordered({r["model"] for r in rows})
    if not models:
        return f"slopes.csv has no fits for run {run} at cut {ctx.cut}"
    fig, axs = plt.subplots(1, 2, figsize=(W1, rows_height(len(models), 2, 2 if ctx.narrow(run) else 1, 2)), sharey=True)
    for ax, (met, pred, title, _) in zip(axs, METRICS):
        model_rows(ctx, ax, models, show=ax is axs[0])
        xs = [pred]
        for i, m in enumerate(models):
            for (bf, bt), dy, hollow in (((4, 8), -0.18, False), ((1, 8), 0.18, True)):
                r = one(rows, model=m, metric=met, bits_from=float(bf), bits_to=float(bt))
                if not r:
                    continue
                ebar(ax, i + dy, r["lo"], r["hi"], ctx.color(m), horizontal=True, lw=0.9)
                mplot(ax, ctx, m, [r["slope"]], [i + dy], line=False, hollow=hollow, ms=3.3)
                xs += [r["slope"], g(r, "lo"), g(r, "hi")]
        ax.axvline(pred, color=INK2, lw=0.8, ls=(0, (3, 2)), zorder=1)
        xs = [v for v in xs if fin(v)]
        d = max(max(xs) - min(xs), 0.05)
        ax.set_xlim(min(xs) - 0.07 * d, max(xs) + 0.07 * d)
        ax.set_title(f"{met.upper()}: predicted {pred:g}".replace("-", "−"))
        ax.set_xlabel(f"slope of log$_2$ mean {met.upper()}\nper payload bit")
    h = [Line2D([], [], color=INK2, marker="o", ls="", markersize=3.4, label="fit over $b$ = 4..8"),
         Line2D([], [], color=INK2, marker="o", ls="", markersize=3.4, markerfacecolor="white", markeredgewidth=0.8, label="fit over $b$ = 1..8"),
         ci_handle(True), ref_handle("predicted slope")]
    legend_below(fig, h, ncol=2)
    foot(fig, [f"{ctx.ds_label(run)}; context length {ctx.cut:,} tokens", NARROW if ctx.narrow(run) else None])
    ctx.save(fig, f"P2_slopes_cut{ctx.cut}" + ctx.suffix(run))


# ------------------------------------------------------------------------------------------------ P3 one-bit steps
def fig_steps(ctx, run):
    rows = [r for r in ctx.slopes or [] if r["run"] == run and r["cut"] == ctx.cut and r["metric"] == "kl" and r["bits_to"] == r["bits_from"] + 1 and fin(r["slope"])]
    models = ctx.ordered({r["model"] for r in rows})
    if not models:
        return f"slopes.csv has no one-bit steps for run {run} at cut {ctx.cut}"
    fig, ax = plt.subplots(figsize=(W1, 2.55 + 0.12 * math.ceil(len(models) / 3)))
    bs = sorted({int(r["bits_from"]) for r in rows})
    for i, m in enumerate(models):
        rs = sorted((r for r in rows if r["model"] == m), key=lambda r: r["bits_from"])
        x = np.array([r["bits_from"] for r in rs]) + dodge(i, len(models))
        y, lo, hi = (np.array([g(r, k) for r in rs]) for k in ("slope", "lo", "hi"))
        ax.plot(x, y, color=ctx.color(m), lw=0.6, alpha=0.5, zorder=2)
        ebar(ax, x, lo, hi, ctx.color(m))
        mplot(ax, ctx, m, x, y, line=False, ms=3.0)
    ax.axhline(-2, color=INK2, lw=0.8, ls=(0, (3, 2)), zorder=1)
    ax.set_xticks(bs)
    ax.set_xticklabels([f"{b}→{b + 1}" for b in bs])
    ax.set_xlim(bs[0] - 0.55, bs[-1] + 0.55)
    ax.set_xlabel("one more payload bit of int:$b$:32, $b$ → $b$ + 1")
    ax.set_ylabel("log$_2$ [ mean KL($b$ + 1) / mean KL($b$) ]")
    ax.grid(axis="x", visible=False)
    legend_below(fig, model_handles(ctx, models, line=False) + [ci_handle(), ref_handle("predicted −2")])
    foot(fig, [f"{ctx.ds_label(run)}; context length {ctx.cut:,} tokens", NARROW if ctx.narrow(run) else None])
    ctx.save(fig, f"P3_one_bit_steps_cut{ctx.cut}" + ctx.suffix(run))


# ------------------------------------------------------------------------------------------------ P4 context scaling
def fig_context(ctx, run):
    data = {}                                    # format -> model -> (cuts, mean, lo, hi)
    for c in CTX_FORMATS:
        for m in ctx.run_models(run):
            pts = [(q, ctx.o(m, run, q, c)) for q in ctx.cuts(m, run)]
            pts = [(q, r) for q, r in pts if g(r, "kl_mean") > 0]
            if pts:
                data.setdefault(c, {})[m] = tuple(np.array(v, float) for v in ([q for q, _ in pts], *([g(r, k) for _, r in pts] for k in ("kl_mean", "kl_lo", "kl_hi"))))
    if not any(len(v[0]) >= 2 for d in data.values() for v in d.values()):
        return f"no model with two or more cuts for run {run}"
    fmts = list(data)
    models = ctx.ordered({m for c in fmts for m in data[c]})
    fig, axs = plt.subplots(1, len(fmts), figsize=(W2, 2.2 + 0.14 * math.ceil((len(models) + 1) / 7)), squeeze=False)
    axs = axs[0]
    lims, all_cuts = [], sorted({q for c in fmts for m in data[c] for q in data[c][m][0]})
    for ax, c in zip(axs, fmts):
        allv = []
        for i, m in enumerate(models):
            if m not in data[c]:
                continue
            q, y, lo, hi = data[c][m]
            x = q * 2.0 ** dodge(i, len(models), 0.16, 0.02)
            ebar(ax, x, lo, hi, ctx.color(m))
            mplot(ax, ctx, m, x, y, ms=3.0)
            allv += list(y) + list(lo) + list(hi)
        lims.append(log_limits(allv, 0.04))
        ax.set_title(FMT_LABEL.get(c, c))
        ax.set_xlabel("context length (tokens)")
    span = max(math.log10(hi / lo) for lo, hi in lims)           # same number of decades in every panel: slopes look alike
    for ax, (lo, hi) in zip(axs, lims):
        mid = 0.5 * (math.log10(lo) + math.log10(hi))
        log_axis(ax, "y", (10 ** (mid - span / 2), 10 ** (mid + span / 2)))
        cut_axis(ax, all_cuts, sparse=True)
    axs[0].set_ylabel("mean KL (bits)")
    legend_below(fig, model_handles(ctx, models) + [ci_handle()], ncol=ncol_for(len(models) + 1))
    foot(fig, [f"{ctx.ds_label(run)}; the vertical axes span the same number of decades", NARROW if ctx.narrow(run) else None])
    ctx.save(fig, "P4_context" + ctx.suffix(run))


def fig_context_slopes(ctx, run):
    rows = [r for r in ctx.context or [] if r["run"] == run and r["metric"] == "kl" and r["config"] in CTX_FORMATS and fin(r["loglog_slope"])]
    fmts = [c for c in CTX_FORMATS if any(r["config"] == c for r in rows)]
    models = ctx.ordered({r["model"] for r in rows})
    if not models:
        return f"context.csv has no slopes for run {run} (needs three or more cuts per model)"
    rng = {m: (int(min(r["cut_from"] for r in rows if r["model"] == m)), int(max(r["cut_to"] for r in rows if r["model"] == m))) for m in models}
    top = max(rng.values(), key=lambda v: (v[1], -v[0]))
    labels = {m: ctx.label(m) + ("" if rng[m] == top else f" ({rng[m][0]:,}–{rng[m][1]:,})") for m in models}
    fig, axs = plt.subplots(1, len(fmts), figsize=(W2, rows_height(len(models), 1, 2 if ctx.narrow(run) else 1, 2)), sharey=True, sharex=True, squeeze=False)
    axs = axs[0]
    xs = [0.0]
    for ax, c in zip(axs, fmts):
        model_rows(ctx, ax, models, labels, show=ax is axs[0])
        for i, m in enumerate(models):
            r = one(rows, model=m, config=c)
            if not r:
                continue
            ebar(ax, i, r["lo"], r["hi"], ctx.color(m), horizontal=True, lw=0.9)
            mplot(ax, ctx, m, [r["loglog_slope"]], [i], line=False, ms=3.4)
            xs += [r["loglog_slope"], g(r, "lo"), g(r, "hi")]
        ax.axvline(0, color=INK2, lw=0.8, ls=(0, (3, 2)), zorder=1)
        ax.set_title(FMT_LABEL.get(c, c))
        ax.set_xlabel("log-log slope of mean KL\nagainst context length")
    xs = [v for v in xs if fin(v)]
    d = max(max(xs) - min(xs), 0.05)
    axs[0].set_xlim(min(xs) - 0.06 * d, max(xs) + 0.06 * d)
    legend_below(fig, [ci_handle(True), ref_handle("no dependence on context length (slope 0)")], ncol=2)
    foot(fig, [f"{ctx.ds_label(run)}; fitted over context lengths {top[0]:,}–{top[1]:,} tokens" + (" unless given in brackets after the model" if any(v != top for v in rng.values()) else ""),
               NARROW if ctx.narrow(run) else None])
    ctx.save(fig, "P4_context_slopes" + ctx.suffix(run))


# ------------------------------------------------------------------------------------------------ P5 keys versus values
def fig_keys_values(ctx, run):
    rows = [r for r in ctx.kv or [] if r["run"] == run and r["cut"] == ctx.cut and r["bits"] in (2, 4, 6, 8) and g(r, "keys_over_values") > 0]
    models = ctx.ordered({r["model"] for r in rows})
    if not models:
        return f"keys_values.csv has no rows for run {run} at cut {ctx.cut}"
    fig, ax = plt.subplots(figsize=(W1, 2.45 + 0.12 * math.ceil((len(models) + 1) / 3)))
    bs = sorted({int(r["bits"]) for r in rows})
    allv = [1.0]
    for i, m in enumerate(models):
        rs = sorted((r for r in rows if r["model"] == m), key=lambda r: r["bits"])
        x = np.array([bs.index(int(r["bits"])) for r in rs]) + dodge(i, len(models))
        y, lo, hi = (np.array([g(r, k) for r in rs]) for k in ("keys_over_values", "lo", "hi"))
        ebar(ax, x, lo, hi, ctx.color(m))
        mplot(ax, ctx, m, x, y, line=False, ms=3.2)
        allv += list(y) + list(lo) + list(hi)
    ax.axhline(1, color=INK2, lw=0.8, ls=(0, (3, 2)), zorder=1)
    log_axis(ax, "y", log_limits(allv, 0.05), plain=True)
    ax.set_xticks(range(len(bs)))
    ax.set_xticklabels([str(b) for b in bs])
    ax.set_xlim(-0.55, len(bs) - 0.45)
    ax.set_xlabel("payload bits $b$ of int:$b$:32")
    ax.set_ylabel("KL(keys only) / KL(values only)")
    ax.grid(axis="x", visible=False)
    for b in range(1, len(bs)):
        ax.axvline(b - 0.5, color=GRID, lw=0.45, zorder=0)
    legend_below(fig, model_handles(ctx, models, line=False) + [ci_handle(), ref_handle("equal cost (ratio 1)")])
    foot(fig, [f"{ctx.ds_label(run)}; context length {ctx.cut:,} tokens; above 1: compressing the keys costs more", NARROW if ctx.narrow(run) else None])
    ctx.save(fig, f"P5_keys_values_cut{ctx.cut}" + ctx.suffix(run))


# ------------------------------------------------------------------------------------------------ P6 persistent versus one-time
def kept_cuts(row):
    out = []
    for k, v in row.items():
        mt = re.fullmatch(r"kept_over_once_at_(\d+)", k)
        if mt and fin(v) and v > 0:
            out.append(int(mt.group(1)))
    return sorted(out)


def fig_kept_ratio(ctx, run):
    rows = {(r["model"], r["format"]): r for r in ctx.kept or [] if r["run"] == run and r["format"] in KEPT_FORMATS and kept_cuts(r)}
    fmts = [f for f in KEPT_FORMATS if any(k[1] == f for k in rows)]
    models = ctx.ordered({k[0] for k in rows})
    if not models:
        return f"kept.csv has no kept_over_once_at_<cut> for run {run}"
    fig, axs = plt.subplots(len(fmts), 1, figsize=(W1, 0.75 + 1.55 * len(fmts) + 0.12 * math.ceil((len(models) + 2) / 3)), sharex=True, sharey=True, squeeze=False)
    axs = axs[:, 0]
    allv, all_cuts = [1.0], sorted({q for r in rows.values() for q in kept_cuts(r)})
    for ax, f in zip(axs, fmts):
        for i, m in enumerate(models):
            r = rows.get((m, f))
            if not r:
                continue
            q = np.array(kept_cuts(r), float)
            y, lo, hi = (np.array([g(r, f"kept_over_once_at_{int(c)}{s}") for c in q]) for s in ("", "_lo", "_hi"))
            x = q * 2.0 ** dodge(i, len(models), 0.3, 0.035)
            ax.plot(x, y, color=ctx.color(m), lw=0.6, alpha=0.5, zorder=2)
            ebar(ax, x, lo, hi, ctx.color(m))
            mplot(ax, ctx, m, x, y, line=False, ms=3.0)
            allv += list(y) + list(lo) + list(hi)
        ax.axhline(1, color=INK2, lw=0.8, ls=(0, (3, 2)), zorder=1)
        ax.set_title(FMT_LABEL.get(f, f))
        ax.set_ylabel("KL kept compressed /\nKL compressed once")
    for ax in axs:
        log_axis(ax, "y", log_limits(allv, 0.04), plain=True)
        cut_axis(ax, all_cuts)
    axs[-1].set_xlabel("context length (tokens)")
    legend_below(fig, model_handles(ctx, models, line=False) + [ci_handle(), ref_handle("equal (ratio 1)")])
    foot(fig, [f"{ctx.ds_label(run)}; same sequences in both arms", NARROW if ctx.narrow(run) else None])
    ctx.save(fig, "P6a_kept_over_once" + ctx.suffix(run))


def log_bins(y, per_octave=3):
    """mean of y over logarithmically spaced position bins (positions >= 1) -> (geometric bin centre, mean)."""
    T = len(y)
    if T < 3:
        return np.array([]), np.array([])
    e = np.unique(np.round(2.0 ** np.arange(0, math.log2(T - 1) + 1e-9, 1.0 / per_octave)).astype(int))
    e = np.append(e[e < T], T)
    xs, ys = [], []
    for a, b in zip(e[:-1], e[1:]):              # positions a .. b-1
        seg = y[a:b]
        seg = seg[np.isfinite(seg)]
        if len(seg):
            xs.append(math.sqrt(a * (b - 1)))
            ys.append(float(seg.mean()))
    return np.array(xs), np.array(ys)


def curve_keys(ctx, run, what):
    out = {}
    for k in ctx.curves or {}:
        p = k.split("|")
        if len(p) == 4 and p[1] == run and p[3] == what:
            out[(p[0], p[2])] = k
    return out


def fig_kl_position(ctx, run):
    if ctx.curves is None:
        return ctx.curves_why
    keys = curve_keys(ctx, run, "kl_by_position")
    have = ctx.ordered({m for m, f in keys if any(f in fam[:2] for fam in POS_FAMILIES) and np.any(ctx.curves[keys[(m, f)]][1:] > 0)})
    if not have:
        return f"curves.npz has no kl_by_position for run {run}"
    pref = [m for m in (ctx.a.rep_models or REP_MODELS) if m in have]
    models = ctx.ordered((pref + [m for m in have if m not in pref])[:4])
    fams = [fam for fam in POS_FAMILIES if any((m, f) in keys and np.any(ctx.curves[keys[(m, f)]][1:] > 0) for m in models for f in fam[:2])]
    fig, axs = plt.subplots(len(fams), 1, figsize=(W1, 0.8 + 1.6 * len(fams) + 0.12 * math.ceil((len(models) + 2) / 3)), sharex=True, squeeze=False)
    axs = axs[:, 0]
    xmax, styles = 2.0, set()
    for ax, (f8, f4, title) in zip(axs, fams):
        allv = []
        for m in models:
            for f, ls in ((f8, "-"), (f4, (0, (2.6, 1.4)))):
                if (m, f) not in keys:
                    continue
                x, y = log_bins(ctx.curves[keys[(m, f)]])
                ok = y > 0
                if not ok.any():
                    continue
                ax.plot(x[ok], y[ok], color=ctx.color(m), ls=ls, lw=1.1 if ls == "-" else 0.9, zorder=3)
                allv += list(y[ok])
                xmax = max(xmax, x[ok].max())
                styles.add(ls == "-")
        log_axis(ax, "y", log_limits(allv, 0.05))
        ax.set_title(title)
        ax.set_ylabel("mean KL (bits)")
    for ax in axs:
        log2_axis(ax, (0.8, xmax * 1.25), which="x")
        ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{int(round(v)):,}"))
        ax.grid(axis="x", visible=False)
    axs[-1].set_xlabel("position (number of preceding tokens)")
    h = [Line2D([], [], color=ctx.color(m), lw=1.1, label=ctx.label(m)) for m in models]
    if True in styles:
        h.append(Line2D([], [], color=NEUTRAL, lw=1.1, label="8-bit payload"))
    if False in styles:
        h.append(Line2D([], [], color=NEUTRAL, lw=0.9, ls=(0, (2.6, 1.4)), label="4-bit payload"))
    legend_below(fig, h)
    foot(fig, [f"{ctx.ds_label(run)}; cache kept compressed at every position; means over sequences and over logarithmic position bins"])
    ctx.save(fig, "P6b_kl_by_position" + ctx.suffix(run))


# ------------------------------------------------------------------------------------------------ P7 greedy generation
def fig_survival(ctx, run):
    if ctx.curves is None:
        return ctx.curves_why
    keys = curve_keys(ctx, run, "gen_survival")
    fmts = [f for f in GEN_FORMATS if any(k[1] == f for k in keys)]
    models = ctx.ordered({m for m, f in keys if f in fmts})
    if not models:
        return f"curves.npz has no gen_survival for run {run}"
    fig, axs = plt.subplots(len(fmts), 1, figsize=(W1, 0.7 + 1.45 * len(fmts) + 0.12 * math.ceil(len(models) / 3)), sharex=True, squeeze=False)
    axs = axs[:, 0]
    G = 2
    for ax, f in zip(axs, fmts):
        for m in models:
            if (m, f) not in keys:
                continue
            s = ctx.curves[keys[(m, f)]]
            t = np.arange(len(s))
            G = max(G, len(s) - 1)
            marks = [int(v) - 1 for v in 2 ** np.arange(0, 12) if v < len(s)]
            ax.plot(t[1:], s[1:], color=ctx.color(m), lw=1.0, marker=ctx.marker(m), markersize=3.0, markeredgecolor="white", markeredgewidth=0.3,
                    markevery=marks, zorder=3)
        ax.set_ylim(-0.04, 1.04)
        ax.set_title(FMT_LABEL.get(f, f))
        ax.set_ylabel("share of sequences\nstill identical")
    for ax in axs:
        log2_axis(ax, (0.85, G * 1.18), which="x")
        ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{int(round(v)):,}"))
        ax.grid(axis="x", visible=False)
    axs[-1].set_xlabel("generated tokens $t$")
    legend_below(fig, model_handles(ctx, models))
    gr = [r for r in ctx.gen or [] if r["run"] == run]
    ns = sorted({int(r["n"]) for r in gr if fin(r["n"])})
    foot(fig, [f"{ctx.ds_label(run)}; greedy continuation of a 64-token prompt, cache kept compressed against the exact cache"
               + (f"; {ns[0]:,} prompts per model" if len(ns) == 1 else ""), NARROW if ctx.narrow(run) else None])
    ctx.save(fig, "P7_generation_survival" + ctx.suffix(run))


# ------------------------------------------------------------------------------------------------ P8 inference precision
def prec_setup(ctx):
    """-> (run, {model: cut}) of the float32-against-other-dtype comparison, or (None, reason)."""
    P = [r for r in ctx.prec or [] if fin(r.get("kl_mean")) and fin(r.get("cut"))]
    runs = {r["run"] for r in P}
    run = PREC_RUN if PREC_RUN in runs else ctx.main if ctx.main in runs else None
    if run is None:
        if ctx.prec is None:
            return None, "precision.csv missing"
        return None, f"precision.csv has no rows for run {PREC_RUN}" + ("" if ctx.main == PREC_RUN else f" (or {ctx.main})")
    if run != PREC_RUN:
        ctx.note(f"inference precision: no run {PREC_RUN}; the precision.csv rows of run {run} are used instead")
    ctx.prec_run_used = run
    cut_of = {}
    for m in ctx.ordered({r["model"] for r in P if r["run"] == run}):
        cs = sorted({int(r["cut"]) for r in P if r["run"] == run and r["model"] == m})
        cut_of[m] = ctx.cut if ctx.cut in cs else cs[-1]
    return run, cut_of


def prec_dtypes(ctx, run):
    seen = [r["other_dtype"] for r in ctx.prec or [] if r["run"] == run]
    return [d for d in ("bfloat16", "float16") if d in seen] + sorted({d for d in seen if d not in ("bfloat16", "float16")})


def cat_points(ctx, ax, models, xs, getter):
    """dodged model points at category positions xs; getter(model, k) -> (mean, lo, hi) or None. Returns the values drawn."""
    allv = []
    for i, m in enumerate(models):
        x, y, lo, hi = [], [], [], []
        for k, x0 in enumerate(xs):
            v = getter(m, k)
            if v and fin(v[0]) and v[0] > 0:
                x.append(x0 + dodge(i, len(models), 0.6, 0.12)); y.append(v[0]); lo.append(v[1]); hi.append(v[2])
        if x:
            ebar(ax, x, lo, hi, ctx.color(m))
            mplot(ax, ctx, m, x, y, line=False, ms=3.4)
            allv += y + lo + hi
    return allv


def fig_precision(ctx):
    run, cut_of = prec_setup(ctx)
    if run is None:
        return cut_of
    dts = prec_dtypes(ctx, run)
    caches = [c for c in ("fp16", "int:8:32", "int:4:32") if any(ctx.val(m, run, q, c, "kl_mean") > 0 for m, q in cut_of.items())]
    cats = [("prec", d) for d in dts] + [("cache", c) for c in caches]
    xs = [i + (0.4 if kind == "cache" else 0.0) for i, (kind, _) in enumerate(cats)]
    models = list(cut_of)
    labels, cut_note = ctx.cut_labels(cut_of)

    def get(m, k):
        kind, what = cats[k]
        r = one(ctx.prec, model=m, run=run, other_dtype=what, cut=float(cut_of[m])) if kind == "prec" else ctx.o(m, run, cut_of[m], what)
        return (g(r, "kl_mean"), g(r, "kl_lo"), g(r, "kl_hi")) if r else None

    fig, ax = plt.subplots(figsize=(W1, 2.6 + 0.12 * math.ceil((len(models) + 1) / 3)))
    allv = cat_points(ctx, ax, models, xs, get)
    if not allv:
        plt.close(fig)
        return f"no positive KL in precision.csv for run {run}"
    log_axis(ax, "y", log_limits(allv, 0.05))
    ax.set_xticks(xs)
    ax.set_xticklabels([f"{w}\ninference" if kind == "prec" else f"{FMT_LABEL.get(w, w)}\ncache" for kind, w in cats])
    ax.set_xlim(xs[0] - 0.6, xs[-1] + 0.6)
    ax.grid(axis="x", visible=False)
    if dts and caches:
        ax.axvline(len(dts) - 0.3, color=NEUTRAL, lw=0.6, zorder=1)
    ax.set_ylabel("mean KL against float32 inference\nwith the exact cache (bits)")
    legend_below(fig, model_handles(ctx, models, labels, line=False) + [ci_handle()])
    foot(fig, [f"{ctx.ds_label(run)}, run {run}; {cut_note}; left: inference precision alone (exact cache), right: cache format alone (float32 inference)",
               NARROW if ctx.narrow(run) else None])
    ctx.save(fig, "P8_inference_precision")


def prec_arms(ctx):
    """-> (base run, {model: cut}, [(run, dtype label)]) for cache formats under each inference precision."""
    run, cut_of = prec_setup(ctx)
    if run is None:
        return None, cut_of, []
    arms = [(run, next((r["dtype"] for r in ctx.one_rows or [] if r["run"] == run and r["dtype"]), "float32"))]
    for pr in PREC_DTYPE_RUNS:
        if any(ctx.val(m, pr, q, c, "kl_mean") > 0 for m, q in cut_of.items() for c in ("int:8:32", "int:4:32")):
            arms.append((pr, next((r["dtype"] for r in ctx.one_rows or [] if r["run"] == pr and r["dtype"]), pr.replace("prec_", ""))))
    return run, cut_of, arms


def fig_precision_cache(ctx):
    run, cut_of, arms = prec_arms(ctx)
    if run is None:
        return cut_of
    if len(arms) < 2:
        return "no run " + " / ".join(PREC_DTYPE_RUNS) + " with int:8:32 or int:4:32 at the cut of the precision comparison"
    fmts = ("int:8:32", "int:4:32")
    cats = [(c, a) for c in fmts for a in arms]
    xs = [i + 0.4 * (i // len(arms)) for i in range(len(cats))]
    models = [m for m in cut_of if any(ctx.val(m, a[0], cut_of[m], c, "kl_mean") > 0 for c in fmts for a in arms[1:])]
    labels, cut_note = ctx.cut_labels({m: cut_of[m] for m in models})

    def get(m, k):
        c, (r_, _) = cats[k]
        r = ctx.o(m, r_, cut_of[m], c)
        return (g(r, "kl_mean"), g(r, "kl_lo"), g(r, "kl_hi")) if r else None

    fig, ax = plt.subplots(figsize=(W1, 2.6 + 0.12 * math.ceil((len(models) + 1) / 3)))
    allv = cat_points(ctx, ax, models, xs, get)
    if not allv:
        plt.close(fig)
        return "no positive KL of int:8:32 / int:4:32 in the precision runs"
    lo, hi = log_limits(allv, 0.05)
    log_axis(ax, "y", (lo, hi * (hi / lo) ** 0.1))
    ax.set_xticks(xs)
    ax.set_xticklabels([a[1] for _, a in cats], fontsize=6)
    ax.set_xlim(xs[0] - 0.6, xs[-1] + 0.6)
    ax.grid(axis="x", visible=False)
    tr = ax.get_xaxis_transform()
    for j, c in enumerate(fmts):
        seg = xs[j * len(arms):(j + 1) * len(arms)]
        ax.text(0.5 * (seg[0] + seg[-1]), 0.985, f"{FMT_LABEL[c]} cache", transform=tr, ha="center", va="top", fontsize=6.3, color=INK2)
    ax.axvline(0.5 * (xs[len(arms) - 1] + xs[len(arms)]), color=NEUTRAL, lw=0.6, zorder=1)
    ax.set_xlabel("inference precision")
    ax.set_ylabel("mean KL (bits)")
    legend_below(fig, model_handles(ctx, models, labels, line=False) + [ci_handle()])
    foot(fig, [f"{ctx.ds_label(run)}, runs {', '.join(a[0] for a in arms)}; {cut_note}; reference: the exact cache decoded in the same precision",
               NARROW if ctx.narrow(run) else None])
    ctx.save(fig, "P8b_cache_under_precision")


# ------------------------------------------------------------------------------------------------ P9 tails
def fig_tails(ctx, run):
    stats = (("kl_median", "median", "o", True), ("kl_mean", "mean", "o", False), ("kl_p95", "95th percentile", "^", False), ("kl_p99", "99th percentile", "D", False))
    fmts = [c for c in ("int:8:32", "int:4:32") if any(ctx.val(m, run, ctx.cut, c, "kl_mean") > 0 for m in ctx.run_models(run))]
    models = [m for m in ctx.run_models(run) if any(ctx.val(m, run, ctx.cut, c, "kl_mean") > 0 for c in fmts)]
    if not models:
        return f"oneshot.csv has no int:8:32 / int:4:32 rows for run {run} at cut {ctx.cut}"
    fig, axs = plt.subplots(1, len(fmts), figsize=(W1, rows_height(len(models), 1, 2)), sharey=True, squeeze=False)
    axs = axs[0]
    for ax, c in zip(axs, fmts):
        model_rows(ctx, ax, models, show=ax is axs[0])
        allv = []
        for i, m in enumerate(models):
            r = ctx.o(m, run, ctx.cut, c)
            v = pos([g(r, k) for k, *_ in stats])
            if not v:
                continue
            col = ctx.color(m)
            ax.plot([min(v), max(v)], [i, i], color=col, lw=0.7, zorder=2)
            for k, _, mk, hollow in stats:
                if g(r, k) > 0:
                    ax.plot(g(r, k), i, marker=mk, ls="", markersize=3.6 if mk == "o" else 3.3, markerfacecolor="white" if hollow else col,
                            markeredgecolor=col, markeredgewidth=0.8 if hollow else 0.3, zorder=4)
            allv += v
        log_axis(ax, "x", log_limits(allv, 0.07), snap=True)
        ax.set_title(FMT_LABEL.get(c, c))
        ax.set_xlabel("KL per context (bits)")
    h = [Line2D([], [], color=INK2, marker=mk, ls="", markersize=3.5, markerfacecolor="white" if hollow else INK2, markeredgewidth=0.8 if hollow else 0.3, label=lab)
         for _, lab, mk, hollow in stats]
    legend_below(fig, h, ncol=4)
    ns = sorted({int(g(ctx.o(m, run, ctx.cut, c), "n")) for m in models for c in fmts if fin(g(ctx.o(m, run, ctx.cut, c), "n"))})
    foot(fig, [f"{ctx.ds_label(run)}; context length {ctx.cut:,} tokens; statistics over " + (f"{ns[0]:,} contexts" if len(ns) == 1 else "the contexts") + " of each model"])
    ctx.save(fig, f"P9_tails_cut{ctx.cut}" + ctx.suffix(run))


# ------------------------------------------------------------------------------------------------ tables
def tex_model(ctx, m):
    return tex_esc(ctx.label(m))


def write_table(ctx, name, header, lines):
    write_text(os.path.join(ctx.out, "tables", name), "\n".join("% " + h for h in header) + "\n" + "\n".join(lines) + "\n")
    ctx.written.append("tables/" + name)
    print("wrote tables/" + name)


def block_head(ctx, run, ncol, extra=""):
    s = f"{ctx.ds_label(run, True)}, run {tex_fmt(run)}{extra}" + (f" ({NARROW})" if ctx.narrow(run) else "")
    return r"\multicolumn{%d}{l}{\emph{%s}} \\" % (ncol, s)


def table_summary(ctx, mode):
    run, body = ctx.main, []
    for m in ctx.run_models(run):
        c = ctx.cut if mode == "ref" else ctx.long_cut(m, run)
        r8, r4 = ctx.o(m, run, c, "int:8:32"), ctx.o(m, run, c, "int:4:32")
        if not (r8 or r4):
            continue
        cells = [tex_model(ctx, m), tex_int(c), tex_int(g(r8 or r4, "n"))]
        for r in (r8, r4):
            cells += [tex_num(tex_sci_ci(g(r, "kl_mean"), g(r, "kl_lo"), g(r, "kl_hi"))), tex_num(tex_sci(g(r, "tv_mean"), 1)),
                      tex_num(fx(100 * g(r, "top1"), 1)), tex_num(fx(g(r, "ppl_ratio"), 4))]
        body.append(" & ".join(cells) + r" \\")
    if not body:
        return f"oneshot.csv has no int:8:32 / int:4:32 rows for run {run}" + (f" at cut {ctx.cut}" if mode == "ref" else "")
    L = [r"\begin{tabular}{lrr rrrr rrrr}", r"\toprule",
         r" & & & \multicolumn{4}{c}{INT8 (\texttt{int:8:32})} & \multicolumn{4}{c}{INT4 (\texttt{int:4:32})} \\", r"\cmidrule(lr){4-7}\cmidrule(lr){8-11}",
         r"Model & Context & Seq. & KL (bits) [95\% int.] & TV & Top-1 (\%) & PPL ratio & KL (bits) [95\% int.] & TV & Top-1 (\%) & PPL ratio \\", r"\midrule"]
    L += body + [r"\bottomrule", r"\end{tabular}"]
    where = f"cut = {ctx.cut}" if mode == "ref" else "cut = the largest cut of each model in the run (column Context)"
    write_table(ctx, f"T1_summary_cut{ctx.cut}.tex" if mode == "ref" else "T1_summary_longest.tex",
                [f"T1 one-time compression, per model. Source: oneshot.csv [run={run}, {where}, config=int:8:32 / int:4:32]; dataset {ctx.dataset(run)}.",
                 "Columns: cut, n, kl_mean [kl_lo, kl_hi] (bits; 95% bootstrap interval over sequences), tv_mean, 100 x top1 (top-1 agreement), ppl_ratio (= 2^dnll_bits).",
                 "Needs booktabs."] + ([NARROW] if ctx.narrow(run) else []), L)


def slope_cell(r, ref, col="slope", flag="predicted_in_interval"):
    """slope [lo, hi], starred when the CSV says the interval excludes ref. Where two decimals would hide that, three are
    written and a bound that rounds to zero keeps its sign (-0.000 = just below zero)."""
    if not r or not fin(r.get(col)):
        return "--"
    out = r.get(flag) is False
    nd = 3 if out and fin(g(r, "lo")) and fin(g(r, "hi")) and round(r["lo"], 2) <= ref <= round(r["hi"], 2) else 2
    return "$" + tex_ci(r[col], g(r, "lo"), g(r, "hi"), (lambda v: f"{v:.{nd}f}") if nd == 3 else (lambda v: fx(v, nd))) + ("^{*}" if out else "") + "$"


def table_slopes(ctx):
    runs = [r for r in dict.fromkeys([ctx.main, SECOND_RUN]) if any(x["run"] == r and x["cut"] == ctx.cut for x in ctx.slopes or [])]
    if not runs:
        return f"slopes.csv has no rows at cut {ctx.cut} for run {ctx.main}"
    L = [r"\begin{tabular}{l rr rr}", r"\toprule", r" & \multicolumn{2}{c}{KL slope (predicted $-2$)} & \multicolumn{2}{c}{TV slope (predicted $-1$)} \\",
         r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}", r"Model & $b=4..8$ & $b=1..8$ & $b=4..8$ & $b=1..8$ \\", r"\midrule"]
    for j, run in enumerate(runs):
        rows = [x for x in ctx.slopes if x["run"] == run and x["cut"] == ctx.cut]
        if len(runs) > 1:
            L += ([r"\addlinespace[3pt]"] if j else []) + [block_head(ctx, run, 5)]
        for m in ctx.ordered({x["model"] for x in rows}):
            L.append(" & ".join([tex_model(ctx, m)] + [slope_cell(one(rows, model=m, metric=met, bits_from=float(a), bits_to=float(b)), pred)
                                                         for met, pred in (("kl", -2.0), ("tv", -1.0)) for a, b in ((4, 8), (1, 8))]) + r" \\")
    L += [r"\midrule", r"\multicolumn{5}{l}{\footnotesize $^{*}$ the 95\% interval does not contain the predicted slope.} \\", r"\bottomrule", r"\end{tabular}"]
    write_table(ctx, f"T2_slopes_cut{ctx.cut}.tex",
                [f"T2 slope of log2(mean KL) and log2(mean TV) against the payload bits b of int:b:32. Source: slopes.csv [run in ({', '.join(runs)}), cut={ctx.cut},",
                 "metric=kl / tv, (bits_from, bits_to) = (4, 8) and (1, 8)]; columns slope [lo, hi] (95% bootstrap interval), predicted_in_interval (star when False).",
                 "Needs booktabs."] + ([f"Runs on wikitext2 / pg19: {NARROW}."] if any(ctx.narrow(r) for r in runs) else []), L)


def table_context(ctx):
    runs = [r for r in dict.fromkeys([ctx.main, SECOND_RUN, LONG_RUN]) if any(x["run"] == r and x["metric"] == "kl" and x["config"] in CTX_FORMATS for x in ctx.context or [])]
    if not runs:
        return "context.csv has no rows for the main, second or long run (needs three or more cuts per model)"
    n = 2 + len(CTX_FORMATS)
    L = [r"\begin{tabular}{ll " + "r" * len(CTX_FORMATS) + "}", r"\toprule",
         "Model & Context lengths & " + " & ".join(tex_fmt(c) for c in CTX_FORMATS) + r" \\", r"\midrule"]
    for j, run in enumerate(runs):
        rows = [x for x in ctx.context if x["run"] == run and x["metric"] == "kl"]
        if len(runs) > 1:
            L += ([r"\addlinespace[3pt]"] if j else []) + [block_head(ctx, run, n)]
        for m in ctx.ordered({x["model"] for x in rows if x["config"] in CTX_FORMATS}):
            r0 = next(x for x in rows if x["model"] == m and x["config"] in CTX_FORMATS)
            L.append(" & ".join([tex_model(ctx, m), tex_int(r0["cut_from"]) + "--" + tex_int(r0["cut_to"])]
                                + [slope_cell(one(rows, model=m, config=c), 0.0, "loglog_slope", "zero_in_interval") for c in CTX_FORMATS]) + r" \\")
    L += [r"\midrule", r"\multicolumn{%d}{l}{\footnotesize $^{*}$ the 95\%% interval does not contain 0 (no dependence on context length).} \\" % n, r"\bottomrule", r"\end{tabular}"]
    write_table(ctx, "T3_context_slopes.tex",
                [f"T3 slope of log2(mean KL) against log2(context length), per format. Source: context.csv [run in ({', '.join(runs)}), metric=kl];",
                 "columns cut_from, cut_to, loglog_slope [lo, hi] (95% bootstrap interval), zero_in_interval (star when False). Needs booktabs."]
                + ([f"Runs on wikitext2 / pg19: {NARROW}."] if any(ctx.narrow(r) for r in runs) else []), L)


def table_kept(ctx):
    run = ctx.main
    rows = [r for r in ctx.kept or [] if r["run"] == run and r["format"] in KEPT_FORMATS]
    if not rows:
        return f"kept.csv has no rows for run {run}"
    L = [r"\begin{tabular}{llr rrr r rr}", r"\toprule",
         r" & & & \multicolumn{3}{c}{Kept compressed, all positions} & \multicolumn{3}{c}{KL kept / KL once [95\% int.]} \\", r"\cmidrule(lr){4-6}\cmidrule(lr){7-9}",
         r"Model & Format & Seq. & KL (bits) & Top-1 (\%%) & PPL ratio & at %s tokens & longest context & at the longest context \\" % f"{ctx.cut:,}".replace(",", "{,}"), r"\midrule"]
    first = True
    for m in ctx.ordered({r["model"] for r in rows}):
        if not first:
            L.append(r"\addlinespace[2pt]")
        first = False
        for j, f in enumerate(x for x in KEPT_FORMATS if one(rows, model=m, format=x)):
            r = one(rows, model=m, format=f)
            cs = kept_cuts(r)
            q = cs[-1] if cs else None
            ratio = lambda c: tex_num(tex_ci(g(r, f"kept_over_once_at_{c}"), g(r, f"kept_over_once_at_{c}_lo"), g(r, f"kept_over_once_at_{c}_hi"), lambda v: sig(v, 2))) if c else "--"
            L.append(" & ".join([tex_model(ctx, m) if j == 0 else "", tex_fmt(f), tex_int(r["n"]), tex_num(tex_sci(g(r, "kl_mean_all_positions"), 2)),
                                 tex_num(fx(100 * g(r, "top1_all_positions"), 1)), tex_num(fx(g(r, "ppl_ratio"), 4)), ratio(ctx.cut if ctx.cut in cs else None),
                                 tex_int(q) if q else "--", ratio(q)]) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    write_table(ctx, "T4_kept_vs_once.tex",
                [f"T4 cache kept compressed at every position (teacher forced) against compressed once, same sequences. Source: kept.csv [run={run}, format in ({', '.join(KEPT_FORMATS)})];",
                 f"columns n, kl_mean_all_positions, 100 x top1_all_positions, ppl_ratio, kept_over_once_at_{ctx.cut} [_lo, _hi], and kept_over_once_at_<c> [_lo, _hi] at the",
                 "largest cut c of the model that has the ratio (column 'longest context'). Both formats are per-token formats (9 bits stored). Needs booktabs."]
                + ([NARROW] if ctx.narrow(run) else []), L)


def table_gen(ctx):
    run = ctx.main
    rows = [r for r in ctx.gen or [] if r["run"] == run and r["format"] in GEN_FORMATS]
    if not rows:
        return f"gen.csv has no rows for run {run}"
    L = [r"\begin{tabular}{llrr rrrrr}", r"\toprule",
         r"Model & Format & Prompts & Tokens & Token agreement (\%) & Identical sequences (\%) & Median first differing token & Identical after 16 (\%) & after 64 (\%) \\", r"\midrule"]
    first = True
    for m in ctx.ordered({r["model"] for r in rows}):
        if not first:
            L.append(r"\addlinespace[2pt]")
        first = False
        for j, f in enumerate(x for x in GEN_FORMATS if one(rows, model=m, format=x)):
            r = one(rows, model=m, format=f)
            L.append(" & ".join([tex_model(ctx, m) if j == 0 else "", tex_fmt(f), tex_int(r["n"]), tex_int(r["steps"]),
                                 tex_num(fx(100 * g(r, "token_agreement"), 1)), tex_num(fx(100 * g(r, "sequences_identical"), 1)),
                                 tex_num(fx(g(r, "first_divergence_median"), 1)) if not g(r, "first_divergence_median") >= g(r, "steps") else r"none in $%d$" % int(r["steps"]),
                                 tex_num(fx(100 * g(r, "identical_after_16"), 1)), tex_num(fx(100 * g(r, "identical_after_64"), 1))]) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    write_table(ctx, "T5_generation.tex",
                [f"T5 greedy continuation of a 64-token prompt with the cache kept compressed, against the exact cache. Source: gen.csv [run={run}, format in ({', '.join(GEN_FORMATS)})];",
                 "columns n, steps, 100 x token_agreement, 100 x sequences_identical, first_divergence_median (0-based index of the first differing token, median over prompts;",
                 "written 'none in <steps>' when the CSV value equals steps, i.e. at least half the continuations never differ),",
                 "100 x identical_after_16, 100 x identical_after_64. No intervals in gen.csv. Needs booktabs."], L)


def table_precision(ctx):
    run, cut_of = prec_setup(ctx)
    if run is None:
        return cut_of
    dts = prec_dtypes(ctx, run)
    caches = ("fp16", "int:8:32", "int:4:32")
    L = [r"\begin{tabular}{lrr " + "r" * (len(dts) + len(caches)) + "}", r"\toprule",
         r" & & & \multicolumn{%d}{c}{Inference precision alone (exact cache)} & \multicolumn{%d}{c}{Cache format alone (float32 inference)} \\" % (len(dts), len(caches)),
         r"\cmidrule(lr){4-%d}\cmidrule(lr){%d-%d}" % (3 + len(dts), 4 + len(dts), 3 + len(dts) + len(caches)),
         "Model & Context & Seq. & " + " & ".join(tex_esc(d) for d in dts) + " & " + " & ".join(tex_fmt(c) for c in caches) + r" \\", r"\midrule"]
    for m, q in cut_of.items():
        pr = [one(ctx.prec, model=m, run=run, other_dtype=d, cut=float(q)) for d in dts]
        cr = [ctx.o(m, run, q, c) for c in caches]
        L.append(" & ".join([tex_model(ctx, m), tex_int(q), tex_int(next((g(r, "n") for r in pr + cr if r), NAN))]
                            + [tex_num(tex_sci_ci(g(r, "kl_mean"), g(r, "kl_lo"), g(r, "kl_hi"))) for r in pr + cr]) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    write_table(ctx, "T6_inference_precision.tex",
                [f"T6 mean KL (bits) [95% bootstrap interval] against the float32 exact-cache decode step. Inference precision: precision.csv [run={run}, other_dtype, cut]",
                 f"columns kl_mean [kl_lo, kl_hi]; cache formats: oneshot.csv [run={run}, same cut, config] columns kl_mean [kl_lo, kl_hi]. Cut = {ctx.cut} where the run has it,",
                 "otherwise the largest cut of the model (column Context). Needs booktabs."] + ([NARROW] if ctx.narrow(run) else []), L)


def table_precision_cache(ctx):
    run, cut_of, arms = prec_arms(ctx)
    if run is None:
        return cut_of
    if len(arms) < 2:
        return "no run " + " / ".join(PREC_DTYPE_RUNS) + " with int:8:32 or int:4:32 at the cut of the precision comparison"
    fmts = ("int:8:32", "int:4:32")
    L = [r"\begin{tabular}{lr " + "r" * (len(fmts) * len(arms)) + "}", r"\toprule",
         " & & " + " & ".join(r"\multicolumn{%d}{c}{%s cache, inference in}" % (len(arms), tex_fmt(c)) for c in fmts) + r" \\",
         "".join(r"\cmidrule(lr){%d-%d}" % (3 + j * len(arms), 2 + (j + 1) * len(arms)) for j in range(len(fmts))),
         "Model & Context & " + " & ".join(tex_esc(a[1]) for _ in fmts for a in arms) + r" \\", r"\midrule"]
    for m, q in cut_of.items():
        rs = [ctx.o(m, a[0], q, c) for c in fmts for a in arms]
        if not any(g(r, "kl_mean") > 0 for r in rs):
            continue
        L.append(" & ".join([tex_model(ctx, m), tex_int(q)] + [tex_num(tex_sci_ci(g(r, "kl_mean"), g(r, "kl_lo"), g(r, "kl_hi"))) for r in rs]) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    write_table(ctx, "T6b_cache_under_precision.tex",
                ["T6b mean KL (bits) [95% bootstrap interval] of a compressed cache against the exact cache, both decoded in the same inference precision.",
                 f"Source: oneshot.csv [run in ({', '.join(a[0] for a in arms)}) = dtype ({', '.join(a[1] for a in arms)}), config=int:8:32 / int:4:32, cut as in T6]; columns kl_mean [kl_lo, kl_hi].",
                 "Needs booktabs."], L)


# ------------------------------------------------------------------------------------------------ macros
def write_macros(ctx):
    run, cut = ctx.main, ctx.cut
    L = ["% Headline numbers of the predictive-divergence runs; generated by code/make_pred_figs.py from the CSVs of analyze_pred.py. Do not edit.",
         f"% Main run {run} (dataset {ctx.dataset(run) or '?'}); reference cut {cut}; 'longest cut' = the largest cut of each model in the run (listed in the comment).",
         "% Min / Max are over the models that have the number; each comment names the CSV, column and filter, and lists the models (n=...).",
         r"% \textbf{??} marks a number that is not in the files yet. KL in bits; agreements in percent (no percent sign in the macro)."]
    names = set()

    def add(name, value, comment, raw=False):
        assert name.isalpha() and name not in names, name
        names.add(name)
        if value is None:
            L.append(r"\newcommand{\Pred%s}{\textbf{??}} %% MISSING (not in the files yet): %s" % (name, comment))
        else:
            L.append(r"\newcommand{\Pred%s}{%s} %% %s" % (name, value if raw else r"\ensuremath{%s}" % value, comment))

    def emit(stem, what, src, vals, fmt, cuts=None):
        vals = {m: v for m, v in vals.items() if fin(v)}
        n = len(vals)
        who = f"n={n} models: " + ", ".join(m + (f"@{cuts[m]}" if cuts else "") for m in vals) if n else "no model has it"
        for tag, f in (("Min", min), ("Max", max)):
            add(stem + tag, fmt(f(vals.values())) if n else None,
                f"{what}: {'minimum' if tag == 'Min' else 'maximum'} over models" + (f" (at {f(vals, key=vals.get)})" if n else "") + f"; {src}; {who}")

    models = ctx.run_models(run)
    longc = {m: ctx.long_cut(m, run) for m in models}
    add("NumModels", str(len(models)) if models else None, f"number of models in oneshot.csv [run={run}]: {', '.join(models) or 'none'}", raw=True)
    add("RefCut", f"{cut:,}".replace(",", "{,}"), "reference context length (cut) of the per-model numbers; --cut", raw=True)
    for tag, f in (("Min", min), ("Max", max)):
        add("LongCut" + tag, f"{f(longc.values()):,}".replace(",", "{,}") if longc else None,
            f"{'smallest' if tag == 'Min' else 'largest'} 'longest cut' over models; column cut of oneshot.csv [run={run}]; " + ", ".join(f"{m}@{c}" for m, c in longc.items()), raw=True)

    # slopes against payload bits
    S = [r for r in ctx.slopes or [] if r["run"] == run and r["cut"] == cut]
    for met, pred, (a, b) in (("kl", -2, (4, 8)), ("kl", -2, (1, 8)), ("tv", -1, (4, 8))):
        rs = {r["model"]: r for r in S if r["metric"] == met and r["bits_from"] == a and r["bits_to"] == b and fin(r["slope"])}
        rs = {m: rs[m] for m in ctx.ordered(rs)}
        stem = f"{met.upper()}Slope{WORDS[a]}{WORDS[b]}"
        src = f"slopes.csv [run={run}, cut={cut}, metric={met}, bits_from={a}, bits_to={b}]"
        emit(stem, f"slope of log2(mean {met.upper()}) per payload bit of int:b:32, fitted over b = {a}..{b}", "column slope of " + src, {m: r["slope"] for m, r in rs.items()}, lambda v: fx(v, 2))
        inside = [m for m, r in rs.items() if r.get("predicted_in_interval") is True]
        add(stem + "NumInside", str(len(inside)) if rs else None,
            f"number of models whose 95% interval of that slope contains the predicted {pred} (of n={len(rs)}); column predicted_in_interval of {src}; inside: {', '.join(inside) or 'none'}; "
            f"outside: {', '.join(m for m in rs if m not in inside) or 'none'}", raw=True)
        add(stem + "NumFitted", str(len(rs)) if rs else None, f"number of models with that fit (denominator of the count above); {src}", raw=True)

    # one-time KL and top-1 agreement of INT8 / INT4
    for cfg, W in (("int:8:32", "Eight"), ("int:4:32", "Four")):
        for where, cuts in (("Long", longc), ("Ref", {m: cut for m in models})):
            desc = "each model's longest cut" if where == "Long" else f"cut {cut}"
            src = f"oneshot.csv [run={run}, config={cfg}, cut={'longest cut of the model' if where == 'Long' else cut}]"
            emit(f"KLInt{W}{where}", f"mean KL (bits) of {cfg}, cache compressed once, at {desc}", "column kl_mean of " + src,
                 {m: ctx.val(m, run, c, cfg, "kl_mean") for m, c in cuts.items()}, lambda v: tex_sci(v, 1), cuts)
            emit(f"TopOneInt{W}{where}", f"top-1 agreement (percent) of {cfg}, cache compressed once, at {desc}", "100 x column top1 of " + src,
                 {m: 100 * ctx.val(m, run, c, cfg, "top1") for m, c in cuts.items()}, lambda v: fx(v, 1), cuts)

    # keys versus values at b = 4
    K = {r["model"]: r["keys_over_values"] for r in ctx.kv or [] if r["run"] == run and r["cut"] == cut and r["bits"] == 4}
    emit("KeysOverValuesFour", "KL with only the keys compressed over KL with only the values compressed, int:4:32", f"column keys_over_values of keys_values.csv [run={run}, cut={cut}, bits=4]",
         {m: K[m] for m in ctx.ordered(K)}, lambda v: sig(v, 3))

    # persistent versus one-time, FPGA format, longest cut of each model that has the ratio
    R, RC = {}, {}
    for m in models:
        r = one(ctx.kept, model=m, run=run, format=FPGA)
        cs = kept_cuts(r) if r else []
        if cs:
            R[m], RC[m] = r[f"kept_over_once_at_{cs[-1]}"], cs[-1]
    emit("KeptOverOnceFpgaLong", f"KL with the cache kept compressed over KL compressed once, {FPGA}, at each model's longest cut",
         f"column kept_over_once_at_<longest cut of the model> of kept.csv [run={run}, format={FPGA}]", R, lambda v: sig(v, 2), RC)

    # greedy generation, FPGA format
    G = {r["model"]: 100 * r["token_agreement"] for r in ctx.gen or [] if r["run"] == run and r["format"] == FPGA}
    emit("GenAgreeFpga", f"greedy generation, share of generated tokens identical to the exact-cache continuation (percent), {FPGA}",
         f"100 x column token_agreement of gen.csv [run={run}, format={FPGA}]", {m: G[m] for m in ctx.ordered(G)}, lambda v: fx(v, 1))

    # inference precision alone
    prun, pcut = prec_setup(ctx)
    for dt, W in (("bfloat16", "Bfloat"), ("float16", "HalfFloat")):
        vals = {m: g(one(ctx.prec, model=m, run=prun, other_dtype=dt, cut=float(q)), "kl_mean") for m, q in pcut.items()} if prun else {}
        emit(f"KL{W}", f"mean KL (bits) of {dt} inference against float32, exact cache",
             f"column kl_mean of precision.csv [run={prun or PREC_RUN}, other_dtype={dt}, cut={cut} if the run has it, else the model's largest]", vals, lambda v: tex_sci(v, 1), pcut if prun else None)
    write_text(os.path.join(ctx.out, "numbers_pred.tex"), "\n".join(L) + "\n")
    ctx.written.append("numbers_pred.tex")
    print(f"wrote numbers_pred.tex ({len(names)} macros, {sum('MISSING' in s for s in L)} missing)")


# ------------------------------------------------------------------------------------------------ README + summary
def write_readme(ctx, present, missing):
    A = os.path.basename(os.path.normpath(ctx.a.analysis)) + "/"
    c = ctx.cut
    L = ["# Predictive-divergence figures, tables and macros (generated by `code/make_pred_figs.py`; re-run, do not edit)",
         f"- Command (from `code/`): `python make_pred_figs.py --analysis {ctx.a.analysis} --out {ctx.a.out} --main {ctx.main}`",
         f"- `P1_bits_cut{c}`, `P1_bits_longest`: mean KL | mean TV vs payload bits b of int:b:32 (log2 axis, 95% bars, grey guide of slope -2 / -1 through the b = 8 geometric mean). From `{A}oneshot.csv` (kl_mean, tv_mean, _lo, _hi).",
         f"- `P2_slopes_cut{c}[_wikitext2_2k]`: fitted slopes over b = 4..8 (filled) and 1..8 (open) with intervals, KL | TV, lines at -2 / -1. `P3_one_bit_steps_cut{c}`: log2 ratio of mean KL for b -> b+1, line at -2. Both from `{A}slopes.csv`.",
         f"- `P4_context[_pg19_long]`: mean KL vs context length for int:8:32, int:4:32, fp16, pow2:8:8 (`{A}oneshot.csv`); `P4_context_slopes[_pg19_long]`: log-log slopes with intervals (`{A}context.csv`, needs >= 3 cuts).",
         f"- `P5_keys_values_cut{c}`: KL(keys only) / KL(values only) at b = 2, 4, 6, 8 with intervals. From `{A}keys_values.csv` (keys_over_values, lo, hi).",
         f"- `P6a_kept_over_once`: KL kept compressed / KL compressed once per cut, pow2:8:8 and int:8:32 per token (`{A}kept.csv`, kept_over_once_at_<cut>); `P6b_kl_by_position`: KL by position, 3-4 models, log position bins (`{A}curves.npz`, kl_by_position).",
         f"- `P7_generation_survival`: share of greedy continuations still identical after t tokens, pow2:8:8 and pow2:4:8. From `{A}curves.npz` (gen_survival).",
         f"- `P8_inference_precision`: KL of bfloat16 / float16 inference vs float32 (`{A}precision.csv`) next to fp16, int:8:32, int:4:32 caches (`{A}oneshot.csv`, same run and cut); `P8b_cache_under_precision`: int:8:32 / int:4:32 KL under each inference precision (runs prec_*).",
         f"- `P9_tails_cut{c}`: median, mean, 95th and 99th percentile KL per model, int:8:32 | int:4:32. From `{A}oneshot.csv` (kl_median, kl_mean, kl_p95, kl_p99).",
         f"- `tables/T1_summary_cut{c}.tex`, `T1_summary_longest.tex` (`oneshot.csv`), `T2_slopes_cut{c}.tex` (`slopes.csv`), `T3_context_slopes.tex` (`context.csv`), `T4_kept_vs_once.tex` (`kept.csv`), `T5_generation.tex` (`gen.csv`), `T6_inference_precision.tex`, `T6b_cache_under_precision.tex` (`precision.csv`, `oneshot.csv`): booktabs `tabular` fragments; the source columns are in each file's header comment.",
         "- `numbers_pred.tex`: `\\Pred...` macros (ranges over models); each line's comment names the CSV, column, filter and models; `\\textbf{??}` = not in the files yet.",
         f"- Conventions: main run `{ctx.main}`, reference cut {c}; 'longest' = each model's largest cut (written next to the model where it differs); bars = 95% bootstrap intervals from the CSVs; for `wikitext2_2k` and `pg19_long` they are too narrow (windows share documents) and labelled so; colour = model ({MODELS_FROM}); 3.4 in or 7.0 in wide, PDF + PNG (200 dpi).",
         f"- Present at the last build: {present}.",
         f"- Missing at the last build (left out everywhere): {missing}."]
    assert len(L) <= 15
    write_text(os.path.join(ctx.out, "README.md"), "\n".join(L) + "\n")
    ctx.written.append("README.md")
    print("wrote README.md")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--analysis", required=True, help="directory written by analyze_pred.py")
    ap.add_argument("--out", required=True, help="output directory for figures, tables/, numbers_pred.tex, README.md")
    ap.add_argument("--main", default="fineweb_2k", help="run name of the main sweep (default fineweb_2k)")
    ap.add_argument("--cut", type=int, default=512, help="reference context length of the per-model figures and tables (default 512)")
    ap.add_argument("--rep-models", nargs="*", default=None, help="models for the KL-by-position figure (default: first four available of a fixed list)")
    a = ap.parse_args()
    ctx = Ctx(a)
    os.makedirs(os.path.join(a.out, "tables"), exist_ok=True)
    for name, t in ctx.tables.items():
        print(f"{name}.csv: " + ("MISSING" if t is None else f"{len(t)} rows"))
    print("curves.npz: " + (ctx.curves_why.replace("curves.npz ", "").upper() if ctx.curves is None else f"{len(ctx.curves)} arrays"))
    print("model colours from", MODELS_FROM)
    if ctx.unknown:
        print("model tags without a fixed colour (drawn grey, listed last):", ", ".join(ctx.unknown))
    runs = ctx.runs()
    if a.main not in runs:
        print(f"!!! main run {a.main} is in none of the tables (runs present: {', '.join(runs) or 'none'})")

    main_r, c = ctx.main, ctx.cut
    jobs = [(f"P1_bits_cut{c}", lambda: fig_bits(ctx, main_r, "ref")), ("P1_bits_longest", lambda: fig_bits(ctx, main_r, "long")),
            (f"P2_slopes_cut{c}", lambda: fig_slopes(ctx, main_r))]
    if SECOND_RUN in runs and SECOND_RUN != main_r:
        jobs.append((f"P2_slopes_cut{c}_{SECOND_RUN}", lambda: fig_slopes(ctx, SECOND_RUN)))
    jobs += [(f"P3_one_bit_steps_cut{c}", lambda: fig_steps(ctx, main_r)), ("P4_context", lambda: fig_context(ctx, main_r)),
             ("P4_context_slopes", lambda: fig_context_slopes(ctx, main_r))]
    if LONG_RUN in runs and LONG_RUN != main_r:
        jobs += [(f"P4_context_{LONG_RUN}", lambda: fig_context(ctx, LONG_RUN)), (f"P4_context_slopes_{LONG_RUN}", lambda: fig_context_slopes(ctx, LONG_RUN))]
    jobs += [(f"P5_keys_values_cut{c}", lambda: fig_keys_values(ctx, main_r)), ("P6a_kept_over_once", lambda: fig_kept_ratio(ctx, main_r)),
             ("P6b_kl_by_position", lambda: fig_kl_position(ctx, main_r)), ("P7_generation_survival", lambda: fig_survival(ctx, main_r)),
             ("P8_inference_precision", lambda: fig_precision(ctx)), ("P8b_cache_under_precision", lambda: fig_precision_cache(ctx)),
             (f"P9_tails_cut{c}", lambda: fig_tails(ctx, main_r)),
             (f"tables/T1_summary_cut{c}.tex", lambda: table_summary(ctx, "ref")), ("tables/T1_summary_longest.tex", lambda: table_summary(ctx, "long")),
             (f"tables/T2_slopes_cut{c}.tex", lambda: table_slopes(ctx)), ("tables/T3_context_slopes.tex", lambda: table_context(ctx)),
             ("tables/T4_kept_vs_once.tex", lambda: table_kept(ctx)), ("tables/T5_generation.tex", lambda: table_gen(ctx)),
             ("tables/T6_inference_precision.tex", lambda: table_precision(ctx)), ("tables/T6b_cache_under_precision.tex", lambda: table_precision_cache(ctx)),
             ("numbers_pred.tex", lambda: write_macros(ctx))]
    for name, fn in jobs:
        try:
            why = fn()
            if why:
                ctx.skipped.append((name, why))
                stale = [e for e in ((".pdf", ".png") if name.startswith("P") else ("",)) if os.path.exists(os.path.join(a.out, name + e))]
                print(f"skipped {name}: {why}" + (" [a file of that name from an earlier build is still in the output directory: STALE]" if stale else ""))
        except Exception:
            plt.close("all")
            ctx.failed.append(name)
            print(f"!!! {name} failed:\n{traceback.format_exc()}", flush=True)

    # ---- what was there, what was not
    known = list(dict.fromkeys([main_r, SECOND_RUN, LONG_RUN, PREC_RUN, *PREC_DTYPE_RUNS]))
    present = "; ".join(f"`{r}`: {', '.join(runs[r])}" for r in known + [r for r in runs if r not in known] if r in runs) or "no run"
    no_run = [r for r in known if r not in runs]
    no_main = [m for m in MODELS if m not in runs.get(main_r, [])]
    no_cut = [m for m in runs.get(main_r, []) if m in ctx.run_models(main_r) and c not in ctx.cuts(m, main_r)]
    sk = "; ".join(f"{n} ({w})" for n, w in ctx.skipped) or "none"
    missing = (f"runs {', '.join('`' + r + '`' for r in no_run) or 'none'}; models without a `{main_r}` run: {', '.join(no_main) or 'none'}; "
               + (f"models of `{main_r}` without cut {c} (absent from the cut-{c} outputs): {', '.join(no_cut)}; " if no_cut else "")
               + f"outputs not produced: {sk}" + (f"; FAILED: {', '.join(ctx.failed)}" if ctx.failed else ""))
    if ctx.prec_run_used and ctx.prec_run_used != PREC_RUN:
        missing += f"; P8 / T6 use the precision rows of run `{ctx.prec_run_used}` because there is no `{PREC_RUN}`"
    try:
        write_readme(ctx, present, missing)
    except Exception:
        ctx.failed.append("README.md")
        print(f"!!! README failed:\n{traceback.format_exc()}", flush=True)
    print("\n== runs present ==")
    for r in known + [r for r in runs if r not in known]:
        if r in runs:
            print(f"  {r:14s} {ctx.dataset(r):12s} {len(runs[r]):2d} models: {', '.join(runs[r])}")
    print("== missing (left out) ==")
    print("  runs:                        ", ", ".join(no_run) or "none")
    print(f"  models without a {main_r} run:", ", ".join(no_main) or "none")
    if no_cut:
        print(f"  models of {main_r} without cut {c}:", ", ".join(no_cut))
    print("== outputs ==")
    print(f"  {len(ctx.written)} files in {a.out}")
    print("  skipped:", sk)
    print("  failed: ", ", ".join(ctx.failed) or "none")
    return 1 if ctx.failed else 0


if __name__ == "__main__":
    sys.exit(main())
