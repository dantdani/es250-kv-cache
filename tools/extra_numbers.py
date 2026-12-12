#!/usr/bin/env python3
"""
Three comparisons quoted in the paper's appendix that code/make_findings.py does not print, from results/analysis/source.csv
(median entropy deficit J per model, deeper layers, Vasicek estimator; twelve larger models):

  1. the earlier estimate from 48 WikiText-2 windows of 256 tokens against the estimate from 4,096 C4 documents
  2. the spread across the four natural-text corpora
  3. model-generated text against C4

    python tools/extra_numbers.py        (from the repository root)
"""
import collections
import csv
import os

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
J = collections.defaultdict(dict)
for r in csv.DictReader(open(os.path.join(ROOT, "results", "analysis", "source.csv"))):
    if r["group"] == "deeper" and r["model"] != "stories260k" and r["J_vasicek_p50"] not in ("", "nan"):
        J[(r["model"], r["source"])][r["dataset"]] = float(r["J_vasicek_p50"])
NAT = ("c4", "fineweb_edu", "wikitext2", "pg19")
for src in ("keys", "values"):
    rows = {m: v for (m, s), v in J.items() if s == src}
    d = [v["wikitext2_orig"] - v["c4"] for v in rows.values() if "wikitext2_orig" in v and "c4" in v]
    sp = [max(v[k] for k in NAT) - min(v[k] for k in NAT) for v in rows.values() if all(k in v for k in NAT)]
    g = [v["generated"] - v["c4"] for v in rows.values() if "generated" in v and "c4" in v]
    o = [v["wikitext2_orig"] for v in rows.values() if "wikitext2_orig" in v]
    print(f"{src}: 48 WikiText-2 windows: median J {min(o):.4f} to {max(o):.4f} bit; minus C4 (4,096 documents): {min(d):+.4f} to {max(d):+.4f} bit ({len(d)} models)")
    print(f"{src}: largest spread of a model across {', '.join(NAT)}: {max(sp):.4f} bit ({len(sp)} models)")
    print(f"{src}: model-generated text minus C4: {min(g):+.4f} to {max(g):+.4f} bit ({len(g)} models)")
