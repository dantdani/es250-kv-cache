"""Shared figure style: one palette, thin marks, recessive axes; text in ink, never in series colour."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK2 = "#52514e"
GRID = "#e4e3de"
# categorical slots, fixed order (blue, orange, aqua validate for all pairs; later slots only side by side)
C = {"blue": "#2a78d6", "orange": "#eb6834", "aqua": "#1baf7a", "yellow": "#eda100", "magenta": "#e87ba4",
     "green": "#008300", "violet": "#6250d6", "red": "#e34948"}
# one-hue ramp for ordered quantities (light -> dark)
SEQ = ["#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#104281", "#0d366b"]
NEUTRAL = "#8a897f"

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
    "axes.edgecolor": NEUTRAL, "axes.labelcolor": INK, "text.color": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.7,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "lines.linewidth": 1.6, "lines.markersize": 6, "legend.frameon": False, "legend.fontsize": 8,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.minor.visible": False, "ytick.minor.visible": False,
    "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight", "axes.titleweight": "bold", "axes.titlelocation": "left",
})


def save(fig, path_no_ext):
    fig.savefig(path_no_ext + ".png")
    fig.savefig(path_no_ext + ".pdf")
    plt.close(fig)
    print("wrote", path_no_ext + ".png")


def boot_ci(per_seq, n=2000, seed=0, f=np.mean):
    """95% interval of f over resampled sequences. per_seq: [N] or [N, k] (resampled along axis 0)."""
    rng = np.random.default_rng(seed)
    x = np.asarray(per_seq, dtype=np.float64)
    idx = rng.integers(0, len(x), (n, len(x)))
    b = np.array([f(x[i], axis=0) for i in idx])
    return np.percentile(b, 2.5, axis=0), np.percentile(b, 97.5, axis=0)


def end_label(ax, x, y, text, dx=4, dy=0, **kw):
    ax.annotate(text, (x, y), xytext=(dx, dy), textcoords="offset points", va="center", fontsize=8, color=INK2, **kw)
