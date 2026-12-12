#!/usr/bin/env python3
"""
Reduce the per-channel arrays written by code/analyze_stream.py to the subset committed in this repository.

The full analysis output is 1.4 GB (103 runs x about 110 arrays per run) and the raw run outputs are 17 GB; neither is
in the repository. This script copies, without changing any value, the arrays that the figures and the per-channel
bound comparison of the paper need, for the main text source of every model:

    results/analysis/per_channel/<model>__c4.npz                       12 larger models and stories260K
    results/analysis/per_channel/stories260k__tinystories_stream.npz   stories260K on its training distribution

kept per source w in (K, V):  w_var, w_distinct, w_deff, w_ac (9 lags), w_J_vasicek (7 snapshots), w_J_vasicek_se,
                              and w|<format>|D, H, Rblk for int:8:32, int:4:32, pow2:8:8:per_token
kept once:                    cols, layer

It also writes results/stream/smol17b/generated/quant.npz with only those distortion arrays ("...|D") of that run that
contain non-finite entries: it is the one run in which some groups could not be coded (docs/METHODS_DEC11.md,
section 8), and code/make_findings.py reports the largest count of non-finite entries over these arrays.

    python tools/reduce_per_channel.py --full /path/to/full/results --out results
"""
import argparse
import os

import numpy as np

FORMATS = ("int:8:32", "int:4:32", "pow2:8:8:per_token")
PER_SOURCE = ("var", "distinct", "deff", "ac", "J_vasicek", "J_vasicek_se")
RUNS = [(m, "c4") for m in ("gpt2", "smol135m", "gpt2medium", "smol360m", "qwen05b", "gpt2large", "tinyllama11b", "qwen15b", "gpt2xl",
                            "smol17b", "mistral7b", "qwen7b", "stories260k")] + [("stories260k", "tinystories_stream")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", required=True, help="results directory that holds the full analysis/per_channel and stream outputs")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    os.makedirs(os.path.join(a.out, "analysis", "per_channel"), exist_ok=True)
    total = 0
    for m, d in RUNS:
        z = np.load(os.path.join(a.full, "analysis", "per_channel", f"{m}__{d}.npz"))
        keep = {"cols": z["cols"], "layer": z["layer"]}
        for w in ("K", "V"):
            for k in PER_SOURCE:
                keep[f"{w}_{k}"] = z[f"{w}_{k}"]
            for f in FORMATS:
                for q in ("D", "H", "Rblk"):
                    keep[f"{w}|{f}|{q}"] = z[f"{w}|{f}|{q}"]
        p = os.path.join(a.out, "analysis", "per_channel", f"{m}__{d}.npz")
        np.savez_compressed(p, **keep)
        total += os.path.getsize(p)
        print(f"{m}__{d}.npz: {len(keep)} arrays, {len(z['cols'])} sampled channels, {os.path.getsize(p) / 1e6:.1f} MB")
    q = np.load(os.path.join(a.full, "stream", "smol17b", "generated", "quant.npz"))
    keep = {k: q[k] for k in q.files if k.endswith("|D") and not np.isfinite(q[k]).all()}
    p = os.path.join(a.out, "stream", "smol17b", "generated", "quant.npz")
    os.makedirs(os.path.dirname(p), exist_ok=True)
    np.savez_compressed(p, **keep)
    total += os.path.getsize(p)
    print(f"stream/smol17b/generated/quant.npz: {len(keep)} arrays, {os.path.getsize(p) / 1e6:.1f} MB")
    print(f"total {total / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
