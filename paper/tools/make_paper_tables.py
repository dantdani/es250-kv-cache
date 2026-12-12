#!/usr/bin/env python3
"""
Four compact booktabs tables for the IEEE paper. Every number is read from a result file; nothing is typed in.

    .venv/bin/python paper/tools/make_paper_tables.py

Writes  paper/tables/tab_cache.tex, tab_pred.tex, tab_est.tex, tab_fpga.tex  (tabular fragments, no float, no caption)
Prints  the cross-checks against docs/FINDINGS_DEC11.md, docs/ESTIMATOR_AUDIT.md, docs/FPGA_CASE_STUDY.md,
        paper/numbers/*.tex and the existing tables in results/figures_{stream,pred}/tables; exit status 1 on a mismatch.

Selectors (conventions of the project, not results): main dataset c4, layer group deeper, estimator vasicek, last
snapshot, format int:8:32; run fineweb_2k, reference cut 512, payload bits 4..8, format pow2:8:8:per_token.
Model order and display names come from MODELS in code/make_stream_figs.py (parsed, not imported).
Only the standard library is used.
"""
import ast, csv, json, math, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
K = os.path.normpath(os.path.join(HERE, "..", ".."))
OUT = os.path.join(K, "paper", "tables")
A, P, E, FP = (os.path.join(K, "results", d) for d in ("analysis", "analysis_pred", "estimator_validation", "fpga"))
STREAM_FIGS = os.path.join(K, "code", "make_stream_figs.py")
FINDINGS = os.path.join(K, "docs", "FINDINGS_DEC11.md")

MAIN_DS, GROUP, EST, FMT = "c4", "deeper", "vasicek", "int:8:32"
RUN, REF_CUT, B_FROM, B_TO = "fineweb_2k", 512, 4, 8
CFG8, CFG4, FPGA_FMT = "int:8:32", "int:4:32", "pow2:8:8:per_token"
PAPER_NAME = {"int:8:32": "INT8", "int:4:32": "INT4", "pow2:8:8:per_token": "P2-8"}   # names used in the paper text
EXP_J, EXP_KL8, EXP_KL4, EXP_KLP, EXP_EST = -3, -6, -3, -4, -3      # display units: 10^EXP bit
NAN = float("nan")


# ------------------------------------------------------------------------------------------------ reading
def rd(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def num(r, col):
    try:
        return float(r[col])
    except (KeyError, TypeError, ValueError):
        return NAN


def fin(x):
    return isinstance(x, (int, float)) and math.isfinite(x)


def sel(rows, **flt):
    def ok(r):
        for k, v in flt.items():
            if isinstance(v, (int, float)):
                if not (fin(num(r, k)) and num(r, k) == v):
                    return False
            elif r.get(k) != v:
                return False
        return True
    return [r for r in rows if ok(r)]


def one(rows, **flt):
    hit = sel(rows, **flt)
    if len(hit) != 1:
        raise SystemExit(f"expected exactly one row for {flt}, found {len(hit)}")
    return hit[0]


def literal_from(path, name):
    """value of a module-level literal assignment `name = ...` (also inside `a, b = x, y`) without importing the module."""
    for node in ast.parse(open(path).read()).body:
        if isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name) and t.id == name:
                    return ast.literal_eval(node.value)
                if isinstance(t, ast.Tuple):
                    ids = [getattr(e, "id", None) for e in t.elts]
                    if name in ids:
                        return ast.literal_eval(node.value)[ids.index(name)]
    raise SystemExit(f"{name} not found in {path}")


def macros(path):
    out = {}
    for line in open(path):
        m = re.match(r"\\newcommand\{\\(\w+)\}\{(.*?)\} % ", line)
        if m:
            v = m.group(2)
            v = re.sub(r"^\\ensuremath\{(.*)\}$", r"\1", v)
            v = re.sub(r"\\times10\^\{(-?\d+)\}", r"e\1", v).replace("{,}", "")
            out[m.group(1)] = v
    return out


# ------------------------------------------------------------------------------------------------ formatting
def fx(x, nd, plus=False):
    if not fin(x):
        return None
    s = f"{x:+.{nd}f}" if plus else f"{x:.{nd}f}"
    if float(s) == 0:
        s = s.lstrip("+-")
    return s


def sig(x, n):
    if not fin(x):
        return None
    if x == 0:
        return "0"
    return f"{x:.{max(n - 1 - int(math.floor(math.log10(abs(x)))), 0)}f}"


def tn(s):
    return "--" if s is None else "$" + s + "$"


def tint(x):
    return "--" if not fin(x) else "$" + f"{int(round(x)):,}".replace(",", "{,}") + "$"


def write(name, comments, lines):
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, name)
    with open(path, "w") as f:
        f.write("".join("% " + c + "\n" for c in comments) + "\n".join(lines) + "\n")
    print(f"wrote {os.path.relpath(path, K)}")


# ------------------------------------------------------------------------------------------------ cross-checks
CHECKS = []          # (ok, table, what, mine, reference string, where)


def parse_ref(s):
    """printed number -> (value, size of its last printed digit)."""
    s = s.strip().replace("\u2212", "-").replace("{,}", "").replace(",", "").rstrip("%")
    m = re.fullmatch(r"([+-]?\d+(?:\.(\d+))?)(?:e([+-]?\d+))?", s)
    if not m:
        return None
    e = int(m.group(3) or 0)
    return float(m.group(1)) * 10.0 ** e, 10.0 ** (e - len(m.group(2) or ""))


def check(tab, what, mine, ref, where, scale=1.0):
    """mine * scale must round to the printed reference."""
    pr = parse_ref(ref) if isinstance(ref, str) else None
    if pr is None or not fin(mine):
        CHECKS.append((False, tab, what, mine, f"{ref!r} (not readable)", where))
        return
    val, unit = pr
    CHECKS.append((abs(mine * scale - val) <= 0.5005 * unit, tab, what, mine * scale, ref, where))


def check_eq(tab, what, mine, ref, where):
    CHECKS.append((str(mine) == str(ref), tab, what, mine, str(ref), where))


def check_range(tab, what, vals, lo, hi, where, scale=1.0):
    vals = [v for v in vals if fin(v)]
    check(tab, what + " (min)", min(vals), lo, where, scale)
    check(tab, what + " (max)", max(vals), hi, where, scale)


def found(tab, text, pattern, where):
    m = re.search(pattern, text)
    if not m:
        CHECKS.append((False, tab, f"sentence not found: {pattern[:70]}", NAN, "?", where))
    return m


def tex_table(path):
    """rows of an existing table: list of cell lists (math delimiters removed); a non-row line is a one-element list."""
    out = []
    for line in open(path):
        line = line.strip()
        if line.startswith("%"):
            continue
        if "&" not in line:
            out.append([line])
            continue
        out.append([c.strip().strip("$").strip() for c in re.sub(r"\\\\\s*$", "", line).split("&")])
    return out


def report_checks():
    bad = [c for c in CHECKS if not c[0]]
    print(f"\ncross-checks: {len(CHECKS)} comparisons, {len(bad)} disagreement(s)")
    for tab in dict.fromkeys(c[1] for c in CHECKS):
        rows = [c for c in CHECKS if c[1] == tab]
        print(f"  [{tab}] {sum(c[0] for c in rows)}/{len(rows)} agree")
        for ok, _, what, mine, ref, where in rows:
            if VERBOSE or not ok:
                m = f"{mine:.6g}" if isinstance(mine, float) else str(mine)
                print(f"    {'ok      ' if ok else 'MISMATCH'} {what}: files {m} | {where} {ref}")
    return len(bad)


# ------------------------------------------------------------------------------------------------ table 1: cache
def table_cache(models, small, standin, label):
    runs, conv, src, bnd = (rd(os.path.join(A, f + ".csv")) for f in ("runs", "convergence", "source", "bounds"))
    n_last = literal_from(STREAM_FIGS, "N_LAST")
    data, order = {}, [m for m in models if m != small] + [small]
    for m in order:
        d = standin[m] if m == small else MAIN_DS
        r = one(runs, model=m, dataset=d)
        man = json.load(open(os.path.join(K, "results", "stream", m, d, "manifest.json")))
        for a, b in (("layers", "n_layers"), ("kv_heads", "n_kv_heads"), ("head_dim", "head_dim"), ("n_seqs", "n_seqs")):
            check_eq("cache", f"{m} {a}: runs.csv = manifest.json", int(num(r, a)), man[b], "manifest")
        check_eq("cache", f"{m}/{d} sequences in runs.csv = last snapshot N_LAST", int(num(r, "n_seqs")), n_last, "make_stream_figs.py")
        x = dict(dataset=d, L=num(r, "layers"), H=num(r, "kv_heads"), dh=num(r, "head_dim"))
        for s in ("keys", "values"):
            c = one(conv, model=m, dataset=d, source=s, group=GROUP, estimator=EST, n_seqs=n_last)
            so = one(src, model=m, dataset=d, source=s, group=GROUP)
            b = one(bnd, model=m, dataset=d, source=s, group=GROUP, format=FMT)
            x[s] = dict(J=num(c, "J_p50"), se=num(c, "J_p50_se"), ac1=num(so, "ac1_p50"), ac32=num(so, "ac32_p50"),
                        below=num(b, "stored_pct_below"), block=num(b, "stored_pct_below_block"),
                        nobench=num(b, "pct_no_benchmark"), stored=num(b, "stored_bits"))
            for nm, v, w in (("J_p50", x[s]["J"], num(so, f"J_{EST}_p50")), ("J_p50_se", x[s]["se"], num(so, f"J_{EST}_p50_se"))):
                CHECKS.append((abs(v - w) <= 1e-12, "cache", f"{m} {s} {nm}: convergence.csv = source.csv", v, repr(w), "source.csv"))
        data[m] = x

    u = 10.0 ** -EXP_J
    L = [r"\begin{tabular}{@{}l r c rr rrr rrr@{}}", r"\toprule",
         r" & & & \multicolumn{2}{c}{Median $J$ ($10^{%d}$ bit) $\pm$ s.e.} & \multicolumn{3}{c}{Median autocorrelation} & "
         r"\multicolumn{3}{c}{\%% below benchmark, %s} \\" % (EXP_J, PAPER_NAME[FMT]),
         r"\cmidrule(lr){4-5}\cmidrule(lr){6-8}\cmidrule(l){9-11}",
         r" & & KV heads & & & keys, & keys, & values, & keys, & keys, & values, \\",
         r"Model & $L$ & $\times$ dim & keys & values & lag 1 & lag 32 & lag 1 & scalar bound & block bench. & scalar bound \\", r"\midrule"]
    for m in order:
        x = data[m]
        if m == small:
            L.append(r"\midrule")
        k, v = x["keys"], x["values"]
        L.append(" & ".join([label[m] + (r"$^\dagger$" if m == small else ""), tint(x["L"]),
                             "$%d\\times%d$" % (x["H"], x["dh"]),
                             tn(fx(u * k["J"], 2) + r" \pm " + fx(u * k["se"], 2)), tn(fx(u * v["J"], 2) + r" \pm " + fx(u * v["se"], 2)),
                             tn(fx(k["ac1"], 3)), tn(fx(k["ac32"], 3)), tn(fx(v["ac1"], 3)),
                             tn(fx(k["below"], 1)), tn(fx(k["block"], 2)), tn(fx(v["below"], 2))]) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    stored = sorted({data[m][s]["stored"] for m in order for s in ("keys", "values")})
    nob = max(data[m][s]["nobench"] for m in order for s in ("keys", "values"))
    write("tab_cache.tex",
          ["tab_cache.tex -- generated by paper/tools/make_paper_tables.py; do not edit. For a table* (double column).",
           f"Rows: the larger models in MODELS order (code/make_stream_figs.py) on dataset {MAIN_DS}; last row {small} on {standin[small]} (dagger).",
           f"L, heads x dim: runs.csv columns layers, kv_heads, head_dim (equal to n_layers, n_kv_heads, head_dim of results/stream/<model>/<dataset>/manifest.json).",
           f"Median J +- s.e.: convergence.csv J_p50, J_p50_se [group={GROUP}, estimator={EST}, n_seqs={n_last}], unit 10^{EXP_J} bit; s.e. = delete-one-document-group jackknife.",
           f"Autocorrelation: source.csv ac1_p50 (keys, values), ac32_p50 (keys) [group={GROUP}]; median over channels; lag in tokens; no unit.",
           f"% below benchmark: bounds.csv [group={GROUP}, format={FMT}; stored rate {', '.join('%g' % s for s in stored)} bits per number with metadata]:",
           "  keys, scalar = stored_pct_below (source=keys): stored rate below the scalar Shannon lower bound;",
           "  keys, block = stored_pct_below_block (source=keys): below the 32-token block benchmark; values, scalar = stored_pct_below (source=values).",
           f"  Percent of the sampled channels that have a benchmark (channels without one: at most {nob:.2f}% in these rows).",
           r"Needs booktabs. Explain in the caption: $^\dagger$ measured on TinyStories.",
           r"Fits \textwidth at \footnotesize with the default \tabcolsep (6pt); recommended: \footnotesize, default \tabcolsep."], L)
    return data, order


def check_cache(data, order, small, label, standin):
    big = [m for m in order if m != small]
    T = "cache"
    col = lambda s, k: [data[m][s][k] for m in big]
    mac = macros(os.path.join(K, "paper", "numbers", "stream.tex"))
    w = "numbers/stream.tex"
    for s, S in (("keys", "Keys"), ("values", "Values")):
        check(T, f"median J {s}, min over 12", min(col(s, "J")), mac.get(f"StreamJ{S}MedianMin"), w + f" \\StreamJ{S}MedianMin")
        check(T, f"median J {s}, max over 12", max(col(s, "J")), mac.get(f"StreamJ{S}MedianMax"), w + f" \\StreamJ{S}MedianMax")
        check(T, f"median J {s}, {small}", data[small][s]["J"], mac.get(f"StreamJ{S}MedianStories"), w + f" \\StreamJ{S}MedianStories")
        check(T, f"jackknife s.e. {s}, max over 12", max(col(s, "se")), mac.get(f"StreamJ{S}JackSEMax"), w + f" \\StreamJ{S}JackSEMax")
        check(T, f"jackknife s.e. {s}, {small}", data[small][s]["se"], mac.get(f"StreamJ{S}JackSEStories"), w + f" \\StreamJ{S}JackSEStories")
        check(T, f"lag-1 autocorrelation {s}, min over 12", min(col(s, "ac1")), mac.get(f"StreamLagOne{S}Min"), w + f" \\StreamLagOne{S}Min")
        check(T, f"lag-1 autocorrelation {s}, max over 12", max(col(s, "ac1")), mac.get(f"StreamLagOne{S}Max"), w + f" \\StreamLagOne{S}Max")
        check(T, f"lag-1 autocorrelation {s}, {small} on {standin[small]}", data[small][s]["ac1"], mac.get(f"StreamLagOne{S}Stories"),
              w + f" \\StreamLagOne{S}Stories")
    for stem, k in (("KeysBelowScalar", "below"), ("KeysBelowBlock", "block")):
        check(T, f"% keys {k}, min over 12", min(col("keys", k)), mac.get("Stream" + stem + "Min"), w + f" \\Stream{stem}Min")
        check(T, f"% keys {k}, max over 12", max(col("keys", k)), mac.get("Stream" + stem + "Max"), w + f" \\Stream{stem}Max")
        check(T, f"% keys {k}, {small} on {standin[small]}", data[small]["keys"][k], mac.get("Stream" + stem + "Stories"), w + f" \\Stream{stem}Stories")

    F, w = open(FINDINGS).read(), "FINDINGS"
    m = found(T, F, r"\| %s \| (\d+) \| ([\d.]+) to ([\d.]+) \| ([\d.]+) to ([\d.]+) \|" % MAIN_DS, w)
    if m:
        check_eq(T, "number of larger models", len(big), m.group(1), w)
        check_range(T, "median J keys", col("keys", "J"), m.group(2), m.group(3), w)
        check_range(T, "median J values", col("values", "J"), m.group(4), m.group(5), w)
    m = found(T, F, r"Median autocorrelation at lag 1: keys (\d+\.\d+) to (\d+\.\d+), values (\d+\.\d+) to (\d+\.\d+)", w)
    if m:
        check_range(T, "lag-1 autocorrelation keys", col("keys", "ac1"), m.group(1), m.group(2), w)
        check_range(T, "lag-1 autocorrelation values", col("values", "ac1"), m.group(3), m.group(4), w)
    m = found(T, F, r"Median autocorrelation at lag 32: keys (\d+\.\d+) to (\d+\.\d+), values", w)
    if m:
        check_range(T, "lag-32 autocorrelation keys", col("keys", "ac32"), m.group(1), m.group(2), w)
    rng = lambda s: (s.split(" to ") * 2)[:2]
    m = found(T, F, r"\| %s \| keys \| ([^|]+) \| [^|]+ \| [^|]+ \| ([^|]+) \|" % re.escape(FMT), w)
    if m:
        check_range(T, "% keys below scalar bound", col("keys", "below"), *rng(m.group(1).strip()), w)
        check_range(T, "% keys below block benchmark", col("keys", "block"), *rng(m.group(2).strip()), w)
    m = found(T, F, r"\| %s \| values \| ([^|]+) \|" % re.escape(FMT), w)
    if m:
        check_range(T, "% values below scalar bound", col("values", "below"), *rng(m.group(1).strip()), w)
    m = found(T, F, r"stories260K \(TinyStories, [^)]*\): median J ([\d.]+) \(keys, s\.e\. ([\d.]+)\) and ([\d.]+) \(values, s\.e\. ([\d.]+)\)", w)
    if m:
        for i, (s, k) in enumerate((("keys", "J"), ("keys", "se"), ("values", "J"), ("values", "se"))):
            check(T, f"{small} {s} {k}", data[small][s][k], m.group(i + 1), w)
    m = found(T, F, r"stories260K \(TinyStories\): ([\d.]+)% of key channels below the scalar lower bound, ([\d.]+)% below the block benchmark; values ([\d.]+)%", w)
    if m:
        for i, (s, k) in enumerate((("keys", "below"), ("keys", "block"), ("values", "below"))):
            check(T, f"{small} % {s} {k}", data[small][s][k], m.group(i + 1), w)

    # existing tables (rows of dataset c4; the small model is on a different dataset there and is not compared)
    tag = {v: k for k, v in label.items()}
    u, base = 10.0 ** -EXP_J, os.path.join(K, "results", "figures_stream", "tables")
    cur = None
    for c in tex_table(os.path.join(base, "T2_entropy_deficit.tex")):
        if len(c) == 12:
            cur = tag.get(c[0], cur if c[0] == "" else None)
            if cur in big and c[1] == "C4":
                for s, j in (("keys", 2), ("values", 7)):
                    a, b = [t.strip() for t in c[j].split(r"\pm")]
                    check(T, f"{cur} median J {s}", data[cur][s]["J"], a, "T2_entropy_deficit.tex", u)
                    check(T, f"{cur} s.e. {s}", data[cur][s]["se"], b, "T2_entropy_deficit.tex", u)
    for c in tex_table(os.path.join(base, "T4_time_structure.tex")):
        if len(c) == 9 and tag.get(c[0]) in big:
            m_ = tag[c[0]]
            for s, k, j in (("keys", "ac1", 1), ("keys", "ac32", 3), ("values", "ac1", 5)):
                check(T, f"{m_} {s} {k}", data[m_][s][k], c[j], "T4_time_structure.tex")
    inside = False
    for c in tex_table(os.path.join(base, "T3_bounds.tex")):
        if len(c) == 1:
            if "multicolumn{7}" in c[0]:
                inside = FMT in c[0]
        elif inside and len(c) == 7 and tag.get(c[0]) in big:
            m_ = tag[c[0]]
            check(T, f"{m_} % keys below scalar", data[m_]["keys"]["below"], c[1], "T3_bounds.tex")
            check(T, f"{m_} % values below scalar", data[m_]["values"]["below"], c[4], "T3_bounds.tex")


# ------------------------------------------------------------------------------------------------ table 2: pred
def table_pred(models, label):
    one_s, slo, kept, gen = (rd(os.path.join(P, f + ".csv")) for f in ("oneshot", "slopes", "kept", "gen"))
    have = {r["model"] for r in sel(one_s, run=RUN)}
    order = [m for m in models if m in have]
    extra = sorted(have - set(models))
    if extra:
        raise SystemExit(f"models of run {RUN} without a MODELS entry: {extra}")
    data, pred = {}, {}
    for m in order:
        cut = max(int(num(r, "cut")) for r in sel(one_s, run=RUN, model=m))
        x = dict(cut=cut)
        for key, cfg in (("kl8", CFG8), ("kl4", CFG4), ("klp", FPGA_FMT)):
            x[key] = num(one(one_s, run=RUN, model=m, cut=cut, config=cfg), "kl_mean")
        for met in ("kl", "tv"):
            r = one(slo, run=RUN, model=m, cut=REF_CUT, metric=met, bits_from=B_FROM, bits_to=B_TO)
            s, lo, hi, p = num(r, "slope"), num(r, "lo"), num(r, "hi"), num(r, "predicted")
            pred.setdefault(met, set()).add(p)
            ins = lo <= p <= hi
            check_eq("pred", f"{m} {met} slope: interval contains the prediction = column predicted_in_interval", ins, r["predicted_in_interval"], "slopes.csv")
            x[met] = (s, lo, hi, ins)
        r = one(kept, run=RUN, model=m, format=FPGA_FMT)
        cuts = sorted(int(mt.group(1)) for k in r for mt in [re.fullmatch(r"kept_over_once_at_(\d+)", k)] if mt and fin(num(r, k)) and num(r, k) > 0)
        x["kcut"], x["ratio"] = (cuts[-1], num(r, f"kept_over_once_at_{cuts[-1]}")) if cuts else (None, NAN)
        check_eq("pred", f"{m}: longest cut with a ratio in kept.csv = longest cut in oneshot.csv", x["kcut"], cut, "oneshot.csv")
        g = one(gen, run=RUN, model=m, format=FPGA_FMT)
        x["ident"], x["steps"], x["gen_n"], x["kept_n"] = 100 * num(g, "sequences_identical"), int(num(g, "steps")), int(num(g, "n")), int(num(r, "n"))
        x["n"] = int(num(one(one_s, run=RUN, model=m, cut=cut, config=CFG8), "n"))
        data[m] = x
    assert all(len(v) == 1 for v in pred.values()), pred
    pk, pt = (next(iter(pred[k])) for k in ("kl", "tv"))
    steps = sorted({data[m]["steps"] for m in order})

    def slope(t, p):
        s, lo, hi, ins = t
        nd = 3 if (not ins and float(f"{lo:.2f}") <= p <= float(f"{hi:.2f}")) else 2
        return "$%s\\,[%s,%s]^{%s}$" % (fx(s, nd), fx(lo, nd), fx(hi, nd), r"\phantom{*}" if ins else "*")

    short = FPGA_FMT.replace(":per_token", "")
    L = [r"\begin{tabular}{@{}l r rrr rr rr@{}}", r"\toprule",
         r" & & \multicolumn{3}{c}{Mean KL at the longest context} & \multicolumn{2}{c}{Slope per payload bit, $b=%d..%d$, %s tokens [95\%% int.]} & "
         r"\multicolumn{2}{c}{%s kept} \\" % (B_FROM, B_TO, f"{REF_CUT:,}", PAPER_NAME[FPGA_FMT]),
         r"\cmidrule(lr){3-5}\cmidrule(lr){6-7}\cmidrule(l){8-9}",
         r" & Context & %s & %s & %s & \multicolumn{1}{c}{$\log_2$ mean KL} & \multicolumn{1}{c}{$\log_2$ mean TV} & KL kept / & identical \\" % (PAPER_NAME[CFG8], PAPER_NAME[CFG4], PAPER_NAME[FPGA_FMT]),
         r"Model & (tokens) & ($10^{%d}$ bit) & ($10^{%d}$ bit) & ($10^{%d}$ bit) & \multicolumn{1}{c}{(predicted $%g$)} & \multicolumn{1}{c}{(predicted $%g$)} & KL once & text (\%%) \\"
         % (EXP_KL8, EXP_KL4, EXP_KLP, pk, pt), r"\midrule"]
    for m in order:
        x = data[m]
        L.append(" & ".join([label[m], tint(x["cut"]), tn(sig(x["kl8"] * 10.0 ** -EXP_KL8, 3)), tn(sig(x["kl4"] * 10.0 ** -EXP_KL4, 3)),
                             tn(sig(x["klp"] * 10.0 ** -EXP_KLP, 3)), slope(x["kl"], pk), slope(x["tv"], pt),
                             tn(sig(x["ratio"], 2)), tn(fx(x["ident"], 1))]) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    ns = lambda k: ", ".join(str(v) for v in sorted({data[m][k] for m in order}))
    write("tab_pred.tex",
          ["tab_pred.tex -- generated by paper/tools/make_paper_tables.py; do not edit. For a table* (double column).",
           f"Rows: the models of run {RUN} (dataset fineweb_edu) in MODELS order (code/make_stream_figs.py).",
           f"Context: largest cut of the model in oneshot.csv [run={RUN}] (tokens).",
           f"Mean KL: oneshot.csv kl_mean [run={RUN}, cut=that cut, config={CFG8} | {CFG4} | {FPGA_FMT}], cache compressed once; {ns('n')} contexts per model;",
           f"  units 10^{EXP_KL8} bit ({CFG8}), 10^{EXP_KL4} bit ({CFG4}), 10^{EXP_KLP} bit ({FPGA_FMT}); 3 significant digits.",
           f"Slopes: slopes.csv slope [lo, hi] [run={RUN}, cut={REF_CUT}, bits_from={B_FROM}, bits_to={B_TO}, metric=kl | tv]: slope of log2(mean KL or TV) per payload bit of int:b:32,",
           f"  95% bootstrap interval; star = interval excludes the prediction (column predicted: {pk:g} for KL, {pt:g} for TV; predicted_in_interval False).",
           "  Three decimals where two would hide that the interval excludes the prediction.",
           f"KL kept / KL once: kept.csv kept_over_once_at_<c> [run={RUN}, format={FPGA_FMT}], c = largest cut with a ratio (= the Context column for every model);",
           f"  cache kept in the format at every position against compressed once; {ns('kept_n')} sequences; 2 significant digits; no unit.",
           f"identical text (%): gen.csv 100 x sequences_identical [run={RUN}, format={FPGA_FMT}]: greedy continuations of {', '.join(map(str, steps))} tokens identical",
           f"  to the exact-cache continuation; {ns('gen_n')} prompts.",
           r"Needs booktabs. Explain in the caption: $^{*}$ the 95\% interval excludes the predicted slope.",
           f"Header '{short} kept' = cache kept in {FPGA_FMT} at every position (last two columns).",
           r"Fits \textwidth at \footnotesize with \setlength{\tabcolsep}{4pt} (recommended)."], L)
    return data, order, (pk, pt)


def check_pred(data, order, label):
    T = "pred"
    col = lambda k: [data[m][k] for m in order]
    mac, w = macros(os.path.join(K, "paper", "numbers", "pred.tex")), "numbers/pred.tex"
    check_eq(T, "number of models", len(order), mac.get("PredNumModels"), w + " \\PredNumModels")
    check_eq(T, "smallest longest cut", min(col("cut")), mac.get("PredLongCutMin"), w + " \\PredLongCutMin")
    check_eq(T, "largest longest cut", max(col("cut")), mac.get("PredLongCutMax"), w + " \\PredLongCutMax")
    for met, M in (("kl", "KL"), ("tv", "TV")):
        s = [data[m][met][0] for m in order]
        check(T, f"{met} slope min", min(s), mac.get(f"Pred{M}SlopeFourEightMin"), w + f" \\Pred{M}SlopeFourEightMin")
        check(T, f"{met} slope max", max(s), mac.get(f"Pred{M}SlopeFourEightMax"), w + f" \\Pred{M}SlopeFourEightMax")
        check_eq(T, f"{met} slope: models without a star", sum(data[m][met][3] for m in order), mac.get(f"Pred{M}SlopeFourEightNumInside"),
                 w + f" \\Pred{M}SlopeFourEightNumInside")
    for k, stem in (("kl8", "PredKLIntEightLong"), ("kl4", "PredKLIntFourLong"), ("ratio", "PredKeptOverOnceFpgaLong")):
        check(T, f"{k} min", min(col(k)), mac.get(stem + "Min"), w + f" \\{stem}Min")
        check(T, f"{k} max", max(col(k)), mac.get(stem + "Max"), w + f" \\{stem}Max")

    F, w = open(FINDINGS).read(), "FINDINGS"
    for met, name, p in (("kl", "KL", "-2"), ("tv", "TV", "-1")):
        m = found(T, F, r"Slope of log2 mean %s against bits, %d-token context: (-?[\d.]+) to (-?[\d.]+) over %d to %d bits "
                        r"\(the 95%% interval contains %s for (\d+) of (\d+) models\)" % (name, REF_CUT, B_FROM, B_TO, p), w)
        if m:
            check_range(T, f"{met} slope", [data[x][met][0] for x in order], m.group(1), m.group(2), w)
            check_eq(T, f"{met} slope: models without a star", sum(data[x][met][3] for x in order), m.group(3), w)
            check_eq(T, f"{met} slope: models", len(order), m.group(4), w)
    for k, cfg in (("kl8", CFG8), ("kl4", CFG4), ("klp", FPGA_FMT)):
        m = found(T, F, r"- %s at the longest context: mean KL ([\d.e+-]+) to ([\d.e+-]+) bit" % re.escape(cfg), w)
        if m:
            check_range(T, f"mean KL {cfg} at the longest context", col(k), m.group(1), m.group(2), w)
    m = found(T, F, r"Persistent against one-time compression, %s, longest context: ratio of mean KL ([\d.]+) to ([\d.]+)" % re.escape(FPGA_FMT), w)
    if m:
        check_range(T, "KL kept / KL once", col("ratio"), m.group(1), m.group(2), w)
    m = found(T, F, r"cache kept in %s: sequences identical to the exact-cache continuation ([\d.]+) to ([\d.]+)%%" % re.escape(FPGA_FMT), w)
    if m:
        check_range(T, "% identical continuations", col("ident"), m.group(1), m.group(2), w)

    tag, base = {v: k for k, v in label.items()}, os.path.join(K, "results", "figures_pred", "tables")
    sci = lambda s: re.fullmatch(r"([\d.]+)\\,\[[^\]]*\]\\times10\^\{(-?\d+)\}", s)
    for c in tex_table(os.path.join(base, "T1_summary_longest.tex")):
        if len(c) == 11 and tag.get(c[0]) in order:
            m_ = tag[c[0]]
            check_eq(T, f"{m_} longest context", data[m_]["cut"], c[1].replace("{,}", ""), "T1_summary_longest.tex")
            for k, j in (("kl8", 3), ("kl4", 7)):
                g = sci(c[j])
                check(T, f"{m_} {k}", data[m_][k], f"{g.group(1)}e{g.group(2)}" if g else c[j], "T1_summary_longest.tex")
    part = None
    for c in tex_table(os.path.join(base, f"T2_slopes_cut{REF_CUT}.tex")):
        if len(c) == 1:
            if "multicolumn{5}" in c[0] and "run" in c[0]:
                part = RUN.replace("_", r"\_") in c[0]
        elif part and len(c) == 5 and tag.get(c[0]) in order:
            m_ = tag[c[0]]
            for met, j in (("kl", 1), ("tv", 3)):
                g = re.fullmatch(r"(-?[\d.]+)\\,\[(-?[\d.]+),\\,(-?[\d.]+)\](\^\{\*\})?", c[j])
                if not g:
                    CHECKS.append((False, T, f"{m_} {met} slope cell not readable", NAN, c[j], f"T2_slopes_cut{REF_CUT}.tex"))
                    continue
                for v, r_ in zip(data[m_][met][:3], g.groups()[:3]):
                    check(T, f"{m_} {met} slope / interval", v, r_, f"T2_slopes_cut{REF_CUT}.tex")
                check_eq(T, f"{m_} {met} slope star", not data[m_][met][3], g.group(4) is not None, f"T2_slopes_cut{REF_CUT}.tex")
    for c in tex_table(os.path.join(base, "T4_kept_vs_once.tex")):
        if len(c) == 9 and tag.get(c[0]) in order and FPGA_FMT.replace("_", r"\_") in c[1]:
            m_ = tag[c[0]]
            check_eq(T, f"{m_} longest cut of the ratio", data[m_]["kcut"], c[7].replace("{,}", ""), "T4_kept_vs_once.tex")
            check(T, f"{m_} KL kept / KL once", data[m_]["ratio"], c[8].split(r"\,")[0], "T4_kept_vs_once.tex")
    for c in tex_table(os.path.join(base, "T5_generation.tex")):
        if len(c) == 9 and tag.get(c[0]) in order and FPGA_FMT.replace("_", r"\_") in c[1]:
            check(T, f"{tag[c[0]]} % identical continuations", data[tag[c[0]]]["ident"], c[5], "T5_generation.tex")


# ------------------------------------------------------------------------------------------------ table 3: estimator
IID = (("gauss", "Gaussian"), ("t10", r"Student-$t$, 10 d.o.f."), ("gg3.0", r"Gen.\ Gaussian, $\beta=3$"),
       ("mix1.0", r"Gauss.\ mixture, sep.\ 1"), ("laplace", "Laplace"))
AR_RHO = ("0.75", "0.9", "0.95")


def table_est():
    S = rd(os.path.join(E, "summary.csv"))
    imp = lambda cfg: one(S, config=cfg, estimator="impl", variant="raw")
    lay = {}                                          # the two AR(1) layouts, from the rows themselves: n -> (S, T, keep)
    for r in sel(S, kind="ar1", dist="gauss", estimator="impl", variant="raw"):
        if (int(num(r, "S")), int(num(r, "keep"))) in ((48, 256), (4096, 32)):
            lay.setdefault(int(num(r, "n")), set()).add((int(num(r, "S")), int(num(r, "T")), int(num(r, "keep"))))
    n1, n2 = sorted(lay)
    assert all(len(v) == 1 for v in lay.values()), lay
    (s1, t1, k1), (s2, t2, k2) = next(iter(lay[n1])), next(iter(lay[n2]))
    data, u = {}, 10.0 ** -EXP_EST
    for d, _ in IID:
        a, b = imp(f"iid_{d}_n{n1}"), imp(f"iid_{d}_n{n2}")
        assert num(a, "J_true") == num(b, "J_true")
        data["iid", d] = dict(J=num(a, "J_true"), b1=num(a, "bias"), b2=num(b, "bias"), s1=num(a, "sd"), s2=num(b, "sd"),
                              R=(int(num(a, "R")), int(num(b, "R"))), se=(num(a, "se_mean"), num(b, "se_mean")))
    for rho in AR_RHO:
        a, b = imp(f"ar1_gauss_rho{rho}_S{s1}_T{t1}_keep{k1}"), imp(f"ar1_gauss_rho{rho}_S{s2}_T{t2}_keep{k2}")
        assert num(a, "J_true") == num(b, "J_true") and float(a["rho"]) == float(rho) == float(b["rho"])
        data["ar1", rho] = dict(J=num(a, "J_true"), b1=num(a, "bias"), b2=num(b, "bias"), s1=num(a, "sd"), s2=num(b, "sd"),
                                R=(int(num(a, "R")), int(num(b, "R"))), se=(num(a, "se_mean"), num(b, "se_mean")))
    cell = lambda x: " & ".join([tn(fx(u * x["J"], 1)), tn(fx(u * x["b1"], 2, True)), tn(fx(u * x["b2"], 2, True)), tn(fx(u * x["s1"], 2)), tn(fx(u * x["s2"], 2))])
    nn = lambda n: f"{n:,}".replace(",", "{,}")
    L = [r"\begin{tabular}{@{}l r rr rr@{}}", r"\toprule",
         r" & & \multicolumn{2}{c}{Bias at $n=$} & \multicolumn{2}{c}{S.d.\ at $n=$} \\", r"\cmidrule(lr){3-4}\cmidrule(l){5-6}",
         r"Source & True $J$ & $%s$ & $%s$ & $%s$ & $%s$ \\" % (nn(n1), nn(n2), nn(n1), nn(n2)), r"\midrule",
         r"\multicolumn{6}{@{}l}{\emph{Independent samples}} \\"]
    L += [f"{lab} & {cell(data['iid', d])} \\\\" for d, lab in IID]
    L += [r"\midrule",
          r"\multicolumn{6}{@{}l}{\emph{Gaussian AR(1); $n$ as $%d\times%d$ and $%s\times%d$ tokens}} \\" % (s1, k1, nn(s2), k2)]
    L += [f"$\\rho={rho}$ & {cell(data['ar1', rho])} \\\\" for rho in AR_RHO]
    L += [r"\bottomrule", r"\end{tabular}"]
    Rs = lambda kind, i: ", ".join(str(v) for v in sorted({x["R"][i] for k, x in data.items() if k[0] == kind}))
    mse = lambda i: max(x["se"][i] for x in data.values()) * u
    write("tab_est.tex",
          ["tab_est.tex -- generated by paper/tools/make_paper_tables.py; do not edit. For a single-column table.",
           "Source: results/estimator_validation/summary.csv, rows estimator=impl (the project's estimator), variant=raw; columns J_true, bias, sd.",
           f"All numbers in 10^{EXP_EST} bit. Bias = mean estimate - true J; s.d. = standard deviation of one estimate over the Monte Carlo replicates.",
           f"Independent samples: configs iid_<dist>_n{n1} and iid_<dist>_n{n2}, dist = {', '.join(d for d, _ in IID)}; replicates R = {Rs('iid', 0)} (n={n1}), {Rs('iid', 1)} (n={n2}).",
           f"Gaussian AR(1), true J = 0: configs ar1_gauss_rho<rho>_S{s1}_T{t1}_keep{k1} (n={n1}: {s1} sequences x {k1} positions, all kept; R = {Rs('ar1', 0)})",
           f"  and ar1_gauss_rho<rho>_S{s2}_T{t2}_keep{k2} (n={n2}: {s2} sequences, {k2} random positions of {t2} kept; R = {Rs('ar1', 1)}).",
           f"Monte Carlo s.e. of the bias (column se_mean): at most {mse(0):.2f} (n={n1}) and {mse(1):.2f} (n={n2}) x 10^{EXP_EST} bit.",
           r"Needs booktabs. Fits \columnwidth at \footnotesize with \setlength{\tabcolsep}{4pt} (recommended)."], L)
    return data, (n1, n2), (s1, t1, k1), (s2, t2, k2)


def check_est(data, ns, lay1, lay2):
    T = "est"
    mac, w = macros(os.path.join(K, "paper", "numbers", "estimator.tex")), "numbers/estimator.tex"
    g, t, gg = data["iid", "gauss"], data["iid", "t10"], data["iid", "gg3.0"]
    for what, v, name in (("sd Gaussian n1", g["s1"], "EstImplSdGaussMain"), ("bias Gaussian n1", g["b1"], "EstRefOffsetMain"),
                          ("bias t10 n1", t["b1"], "EstImplBiasTtenMain"), ("bias t10 n2", t["b2"], "EstImplBiasTtenBig"),
                          ("bias gg3 n1", gg["b1"], "EstImplBiasGGthreeMain"), ("bias AR(1) 0.9, 48x256", data["ar1", "0.9"]["b1"], "EstImplBiasArNinetyMain"),
                          ("bias AR(1) 0.95, 48x256", data["ar1", "0.95"]["b1"], "EstImplBiasArNinetyFiveMain"),
                          ("bias AR(1) 0.95, 4096x32", data["ar1", "0.95"]["b2"], "EstImplBiasArNinetyFiveThin")):
        check(T, what, v, mac.get(name), w + " \\" + name)
    F, w = open(FINDINGS).read(), "FINDINGS"
    m = found(T, F, r"standard deviation ([\d.]+) bit per channel at n = 12,288 and ([\d.]+) at n = 131,072; its mean is (-?[\d.]+) and (-?[\d.]+) bit", w)
    if m:
        for v, r_, what in zip((g["s1"], g["s2"], g["b1"], g["b2"]), m.groups(), ("sd Gaussian n1", "sd Gaussian n2", "bias Gaussian n1", "bias Gaussian n2")):
            check(T, what, v, r_, w)
    m = found(T, F, r"Student-t with 10 degrees of freedom \(true J ([\d.]+)\): bias (-?[\d.]+) at n = 12,288, (-?[\d.]+) at 131,072", w)
    if m:
        for v, r_, what in zip((t["J"], t["b1"], t["b2"]), m.groups(), ("true J t10", "bias t10 n1", "bias t10 n2")):
            check(T, what, v, r_, w)
    m = found(T, F, r"Generalized Gaussian with exponent 3 \(true J ([\d.]+)\): ([+-]?[\d.]+) and ([+-]?[\d.]+)\.", w)
    if m:
        for v, r_, what in zip((gg["J"], gg["b1"], gg["b2"]), m.groups(), ("true J gg3", "bias gg3 n1", "bias gg3 n2")):
            check(T, what, v, r_, w)
    m = found(T, F, r"48 x 256 layout\): bias ([+-][\d.]+) at rho = 0\.75, ([+-][\d.]+) at 0\.9, ([+-][\d.]+) at 0\.95; "
                    r"with 4,096 sequences and 32 positions each: ([+-][\d.]+) at 0\.95", w)
    if m:
        for v, r_, what in zip((data["ar1", "0.75"]["b1"], data["ar1", "0.9"]["b1"], data["ar1", "0.95"]["b1"], data["ar1", "0.95"]["b2"]), m.groups(),
                               ("bias AR(1) 0.75, 48x256", "bias AR(1) 0.9, 48x256", "bias AR(1) 0.95, 48x256", "bias AR(1) 0.95, 4096x32 (impl)")):
            check(T, what, v, r_, w)
    # ESTIMATOR_AUDIT.md, table 3 (impl bias in 10^-3 bit)
    Au, w, u = open(os.path.join(K, "docs", "ESTIMATOR_AUDIT.md")).read(), "ESTIMATOR_AUDIT", 10.0 ** -EXP_EST
    for key, pat in (("b1", r"\| 48 × 256, all positions \| [\d,]+ \| (\S+) ± \S+ \| (\S+) ± \S+ \| (\S+) ± \S+ \|"),
                     ("b2", r"\| 4,096 × 512, 32 kept \| [\d,]+ \| (\S+) ± \S+ \| (\S+) ± \S+ \| (\S+) ± \S+ \|")):
        m = found(T, Au, pat, w)
        if m:
            for rho, r_ in zip(AR_RHO, m.groups()):
                check(T, f"bias AR(1) {rho}, {key}", data["ar1", rho][key], r_, w, u)
    # the rounded per-table CSVs of the validation
    w = "tables/iid_bias_sd_rmse.csv"
    for r in sel(rd(os.path.join(E, "tables", "iid_bias_sd_rmse.csv")), estimator="impl", variant="raw"):
        for i, n in enumerate(ns):
            if ("iid", r["source"]) in data and int(num(r, "n")) == n:
                x = data["iid", r["source"]]
                for k, c in ((f"b{i + 1}", "bias"), (f"s{i + 1}", "sd"), ("J", "J_true")):
                    CHECKS.append((abs(x[k] - num(r, c)) <= 1e-5 * max(abs(x[k]), 1e-6) + 1e-9, T, f"{r['source']} n={n} {c}", x[k], r[c], w))
    w = "tables/ar1_bias_sd.csv"
    for r in sel(rd(os.path.join(E, "tables", "ar1_bias_sd.csv")), marginal="gauss", estimator="impl", variant="raw"):
        for i, (s_, t_, k_) in enumerate((lay1, lay2)):
            rho = f"{num(r, 'rho'):g}"
            if (int(num(r, "S")), int(num(r, "T")), int(num(r, "keep"))) == (s_, t_, k_) and ("ar1", rho) in data:
                x = data["ar1", rho]
                for k, c in ((f"b{i + 1}", "bias"), (f"s{i + 1}", "sd")):
                    CHECKS.append((abs(x[k] - num(r, c)) <= 1e-5 * max(abs(x[k]), 1e-6) + 1e-9, T, f"AR(1) rho={rho} S={s_} {c}", x[k], r[c], w))


# ------------------------------------------------------------------------------------------------ table 4: FPGA
FPGA_ROWS = (("cache_only", "Cache only (int8)"), ("weight_only", "Weights only (FP4)"), ("activation_only", "Activations only (int8)"),
             ("weights_and_activations", r"Weights, act., tables$^{a}$"), ("combined", "Combined, as built"))
EVID = {"software simulation (fp32 model)": "emul.", "software simulation (golden model)": "bit-exact"}


def table_fpga():
    J = json.load(open(os.path.join(FP, "fpga_numbers.json")))
    by = {n["id"]: n for n in J["numbers"]}
    data = {}
    for rid, _ in FPGA_ROWS:
        kl, tv, ag = by[rid + "_kl"], by[rid + "_tv"], by[rid + "_agree"]
        assert kl["unit"] == "bits/token" and ag["unit"] == "%", (kl["unit"], ag["unit"])
        ev = {kl["evidence"], tv["evidence"], ag["evidence"]}
        assert len(ev) == 1 and next(iter(ev)) in EVID, ev
        ci = json.loads(kl["ci95"]) if isinstance(kl["ci95"], str) else kl["ci95"]
        data[rid] = dict(kl=float(kl["value"]), lo=float(ci[0]), hi=float(ci[1]), tv=float(tv["value"]), ag=float(ag["value"]),
                         ev=EVID[next(iter(ev))], src=kl["source"])
    nd = lambda v: 4 if abs(v) < 0.1 else 3
    L = [r"\begin{tabular}{@{}l r r r l@{}}", r"\toprule",
         r"Quantized & KL (bit/token) & & Top-1 & \\",
         r"component & [95\% int.] & TV & (\%) & Evidence \\", r"\midrule"]
    for rid, lab in FPGA_ROWS:
        x = data[rid]
        n = nd(x["kl"])
        L.append(" & ".join([lab, "$%s\\,[%s,%s]$" % (fx(x["kl"], n), fx(x["lo"], n), fx(x["hi"], n)), tn(fx(x["tv"], 3)), tn(fx(x["ag"], 1)), x["ev"]]) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    write("tab_fpga.tex",
          ["tab_fpga.tex -- generated by paper/tools/make_paper_tables.py; do not edit. For a single-column table.",
           "Source: results/fpga/fpga_numbers.json, list 'numbers', ids <row>_kl (value, ci95), <row>_tv, <row>_agree, field evidence, with",
           "  <row> = " + ", ".join(r for r, _ in FPGA_ROWS) + " (the five rows of docs/FPGA_CASE_STUDY.md section 2).",
           "Underlying files: " + "; ".join(dict.fromkeys(re.sub(r":.*$", "", data[r]["src"]) for r, _ in FPGA_ROWS)) + ".",
           "Against the fp32 model, teacher forcing, natural text; KL in bits per token with a 95% bootstrap interval over sequences;",
           "TV = total variation distance (no unit); Top-1 = top-1 agreement in percent.",
           "Evidence: emul. = " + next(k for k, v in EVID.items() if v == "emul.") + " (one component quantized, not bit-exact);",
           "  bit-exact = " + next(k for k, v in EVID.items() if v == "bit-exact") + " (bit-exact model of the accelerator). No hardware measurement.",
           r"Explain in the caption: $^{a}$ weights, activations and lookup tables quantized, cache at 16 bits.",
           r"Needs booktabs. Fits \columnwidth at \footnotesize with \setlength{\tabcolsep}{3pt} (required: 2.9pt too wide at 4pt)."], L)
    return data


def check_fpga(data):
    T = "fpga"
    mac, w = macros(os.path.join(K, "paper", "numbers", "fpga.tex")), "numbers/fpga.tex"
    stem = {"cache_only": "CacheOnly", "weight_only": "WeightOnly", "activation_only": "ActOnly", "weights_and_activations": "WeightAct", "combined": "Combined"}
    for rid, _ in FPGA_ROWS:
        for k, pre in (("kl", "FpgaKl"), ("tv", "FpgaTv"), ("ag", "FpgaAgree")):
            check(T, f"{rid} {k}", data[rid][k], mac.get(pre + stem[rid]), w + " \\" + pre + stem[rid])
    doc, w = open(os.path.join(K, "docs", "FPGA_CASE_STUDY.md")).read(), "FPGA_CASE_STUDY"
    sec = doc.split("## 2.")[1].split("## 3.")[0]
    rows = re.findall(r"^\| [^|]+ \| ([\d.]+) \[([\d.]+), ([\d.]+)\] \| ([\d.]+) \| ([\d.]+)%[^|]*\| \[([A-Z])\][^|]*\|$", sec, flags=re.M)
    check_eq(T, "rows in section 2", len(FPGA_ROWS), len(rows), w)
    tagof = {"F": "emul.", "G": "bit-exact"}
    for (rid, _), r in zip(FPGA_ROWS, rows):
        for k, r_ in zip(("kl", "lo", "hi", "tv", "ag"), r[:5]):
            check(T, f"{rid} {k}", data[rid][k], r_, w)
        check_eq(T, f"{rid} evidence", data[rid]["ev"], tagof.get(r[5], r[5]), w)
    # the CSV twin of the JSON and the decomposition file
    by = {r["id"]: r for r in rd(os.path.join(FP, "fpga_table.csv"))}
    for rid, _ in FPGA_ROWS:
        for k, suf, c in (("kl", "_kl", "value"), ("lo", "_kl", "ci95_low"), ("hi", "_kl", "ci95_high"), ("tv", "_tv", "value"), ("ag", "_agree", "value")):
            CHECKS.append((abs(data[rid][k] - num(by[rid + suf], c)) <= 1e-12, T, f"{rid} {k}", data[rid][k], by[rid + suf][c], "fpga_table.csv"))
    D = json.load(open(os.path.join(FP, "decomp_natlong.json")))["vs_fp32_reference"]
    for rid, key in (("weight_only", "W_fp4_weights_only"), ("activation_only", "Aq_int8_activations_only"), ("cache_only", "K_int8_cache_only"),
                     ("weights_and_activations", "golden_C_k16_v16"), ("combined", "golden_D_k8_v8")):
        CHECKS.append((abs(data[rid]["kl"] - D[key]["kl"][0]) <= 1e-9, T, f"{rid} kl", data[rid]["kl"], repr(D[key]["kl"][0]), "decomp_natlong.json"))
        CHECKS.append((abs(data[rid]["ag"] - 100 * D[key]["agree"][0]) <= 1e-6, T, f"{rid} agree", data[rid]["ag"], repr(100 * D[key]["agree"][0]), "decomp_natlong.json"))


# ------------------------------------------------------------------------------------------------ main
VERBOSE = "-v" in sys.argv[1:]

if __name__ == "__main__":
    MODELS = literal_from(STREAM_FIGS, "MODELS")
    SMALL, STANDIN = literal_from(STREAM_FIGS, "SMALL"), literal_from(STREAM_FIGS, "STANDIN")
    order = sorted(MODELS, key=lambda m: MODELS[m][1])
    label = {m: MODELS[m][0] for m in MODELS}
    d, o = table_cache(order, SMALL, STANDIN, label)
    check_cache(d, o, SMALL, label, STANDIN)
    d, o, _ = table_pred([m for m in order if m != SMALL], label)
    check_pred(d, o, label)
    check_est(*table_est())
    check_fpga(table_fpga())
    sys.exit(1 if report_checks() else 0)
