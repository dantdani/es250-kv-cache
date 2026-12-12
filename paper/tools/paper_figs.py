#!/usr/bin/env python3
"""
Paper-styled versions of nine figures (same data, colours and content as code/make_stream_figs.py and
code/make_pred_figs.py), plus one compact variant of F6.

    ../../.venv/bin/python paper_figs.py             # writes PDF + PNG into tools/figs_out/
    ../../.venv/bin/python paper_figs.py --install   # ... and copies them into paper/figures/

Nothing under code/ or results/ is written: the two scripts are imported unchanged (no .pyc is written) and their
own figure functions are called; only three things differ from the originals:
  1. type: STIXGeneral (Times-like) with the STIX math fonts; no text below 7 pt (labels and titles 8 pt);
  2. the grey note that make_pred_figs.py draws under each figure (foot) is not drawn and the strip it reserved is
     taken off the figure height; the note texts are printed on stdout (they belong in the LaTeX captions);
  3. F6_autocorrelation_wide: keys | values side by side, 7.0 in x 2.3 in, one legend on the right.
"""
import os
import sys

sys.dont_write_bytecode = True                   # importing from code/ must not create code/__pycache__ files
import argparse, shutil, textwrap, warnings

TOOLS = os.path.dirname(os.path.abspath(__file__))
K = os.path.abspath(os.path.join(TOOLS, "..", ".."))
sys.path.insert(0, os.path.join(K, "code"))

MIN_PT = 7.0
PAPER_RC = {"font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
            "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7}
STREAM = ("F2_text_sources", "F5_memory", "F6_autocorrelation", "F6_autocorrelation_wide")
PRED = ("P1_bits_longest", "P2_slopes_cut512", "P4_context", "P6a_kept_over_once", "P7_generation_survival", "P8_inference_precision")
NOTES, SIZES = {}, {}
# code identifiers of the cache formats -> names used in the paper (longest first)
RENAME = (("pow2:8:8 (FPGA)", "P2-8 (accelerator)"), ("pow2:4:8 (FPGA, 4-bit)", "P2-4 (4-bit variant)"), ("pow2:8:8", "P2-8"), ("pow2:4:8", "P2-4"),
          ("int:$b$:32", "INT$b$"), ("int:b:32", "INT$b$"), ("int:8:32", "INT8"), ("int:4:32", "INT4"), ("fp16", "FP16"))


def patch_save(mod):
    """every text at least MIN_PT; remember the size and the note that was not drawn."""
    import matplotlib.text as mtext
    orig = mod.Ctx.save

    def save(self, fig, name):
        for t in fig.findobj(mtext.Text):                      # format names as written in the paper
            s0 = t.get_text()
            s1 = s0
            for old, new in RENAME:
                s1 = s1.replace(old, new)
            if s1 != s0:
                t.set_text(s1)
        for ax in fig.axes:                                    # tick labels are rebuilt at draw time: set them through the axis
            for get, put in ((ax.get_xticklabels, ax.set_xticklabels), (ax.get_yticklabels, ax.set_yticklabels)):
                old = [t.get_text() for t in get()]
                new = list(old)
                for o, n in RENAME:
                    new = [x.replace(o, n) for x in new]
                if new != old:
                    put(new)
        small = 0
        for t in fig.findobj(mtext.Text):
            if t.get_text().strip() and t.get_fontsize() < MIN_PT - 1e-9:
                t.set_fontsize(MIN_PT)
                small += 1
        sizes = [t.get_fontsize() for t in fig.findobj(mtext.Text) if t.get_text().strip()]
        NOTES[name] = getattr(fig, "_removed_note", [])
        SIZES[name] = tuple(fig.get_size_inches())
        print(f"  {name}: {SIZES[name][0]:.2f} x {SIZES[name][1]:.2f} in, smallest text {min(sizes):g} pt" + (f" ({small} raised to {MIN_PT:g})" if small else ""))
        orig(self, fig, name)

    mod.Ctx.save = save


def foot_removed(fig, lines):
    """replaces make_pred_figs.foot: no note; the strip that foot() would have reserved is taken off the height."""
    w, h = fig.get_size_inches()
    fig._removed_note = [s for s in lines if s]
    wrapped = [t for s in lines if s for t in textwrap.wrap(s, int(w * 21.5))]
    if wrapped:
        fig.set_size_inches(w, h - (0.05 + 0.1 * len(wrapped)))


def fig_autocorr_wide(S, ctx):
    """F6 with the two panels side by side (same lines as S.fig_autocorr)."""
    import numpy as np
    import matplotlib.pyplot as plt
    import matplotlib.ticker as mticker
    ents = ctx.npz_entries()
    if not ents:
        return f"no per_channel npz on {ctx.main}"
    fig, axs = plt.subplots(1, 2, figsize=(S.W2, 2.3), sharex=True)
    drawn = []
    for ax, (src, w, title) in zip(axs, S.SOURCES):
        for m, d in ents:
            med = S.median_ac(ctx, m, d, w, src)
            if med is None:
                continue
            ok = np.isfinite(med)
            ax.plot(np.array(S.LAGS)[ok], med[ok], color=ctx.color(m), marker=ctx.marker(m), markeredgecolor="white", markeredgewidth=0.3, zorder=3)
            if (m, d) not in drawn:
                drawn.append((m, d))
        ax.set_title(title)
        ax.set_xscale("log", base=2)
        ax.set_xticks([1, 2, 4, 8, 16, 32, 64, 128]); ax.set_xticklabels(["1", "2", "4", "8", "16", "32", "64", "128"])
        ax.xaxis.set_minor_locator(mticker.NullLocator())
        ax.axhline(0, color=S.NEUTRAL, lw=0.6, zorder=2)
        ax.set_xlabel("lag (tokens)")
    if not drawn:
        plt.close(fig)
        return "no usable autocorrelation arrays"
    axs[0].set_ylabel("median autocorrelation")
    fig.legend(handles=S.model_handles(ctx, drawn) + ctx.dagger_handles(drawn), loc="outside right center")
    ctx.save(fig, "F6_autocorrelation_wide")


def run(jobs):
    import matplotlib.pyplot as plt
    bad = []
    for name, fn in jobs:
        why = fn()
        if why:
            bad.append(f"{name}: {why}")
        plt.close("all")
    return bad


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=os.path.join(TOOLS, "figs_out"))
    ap.add_argument("--install", action="store_true", help="copy the figures into paper/figures/")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    warnings.simplefilter("always")              # a missing glyph must be seen

    import matplotlib.pyplot as plt
    import make_stream_figs as S                 # sets its rcParams on import
    plt.rcParams.update(PAPER_RC)
    patch_save(S)
    ctx = S.Ctx(argparse.Namespace(analysis=os.path.join(K, "results", "analysis"), out=a.out, dataset="c4", est_sd=0.0008, no_standin=False))
    bad = run([("F2_text_sources", lambda: S.fig_sources(ctx)), ("F5_memory", lambda: S.fig_memory(ctx)),
               ("F6_autocorrelation", lambda: S.fig_autocorr(ctx)), ("F6_autocorrelation_wide", lambda: fig_autocorr_wide(S, ctx))])
    stream_notes = list(ctx.notes)

    import make_pred_figs as P                   # sets its rcParams on import (also mathtext.default = regular, as in the originals)
    plt.rcParams.update(PAPER_RC)
    patch_save(P)
    P.foot = foot_removed
    main_run = "fineweb_2k"
    ctx = P.Ctx(argparse.Namespace(analysis=os.path.join(K, "results", "analysis_pred"), out=a.out, main=main_run, cut=512, rep_models=None))
    bad += run([("P1_bits_longest", lambda: P.fig_bits(ctx, main_run, "long")), ("P2_slopes_cut512", lambda: P.fig_slopes(ctx, main_run)),
                ("P4_context", lambda: P.fig_context(ctx, main_run)), ("P6a_kept_over_once", lambda: P.fig_kept_ratio(ctx, main_run)),
                ("P7_generation_survival", lambda: P.fig_survival(ctx, main_run)), ("P8_inference_precision", lambda: P.fig_precision(ctx))])

    print("\n== notes removed from the figures (for the captions) ==")
    for name in STREAM + PRED:
        print(f"  {name}: " + (" | ".join(NOTES.get(name) or []) or "(none: the script draws no note in this figure)"))
    for s in stream_notes + list(ctx.notes):
        print("  script note:", s)
    missing = [n for n in STREAM + PRED if not all(os.path.exists(os.path.join(a.out, n + e)) for e in (".pdf", ".png"))]
    if bad or missing:
        print("!!! not produced:", "; ".join(bad) or ", ".join(missing))
        return 1
    if a.install:
        dst = os.path.join(K, "paper", "figures")
        for n in STREAM + PRED:
            for e in (".pdf", ".png"):
                shutil.copyfile(os.path.join(a.out, n + e), os.path.join(dst, n + e))
        print(f"installed {2 * len(STREAM + PRED)} files in {dst}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
