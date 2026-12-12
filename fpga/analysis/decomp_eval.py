"""Weight-only and activation-only rows of the accelerator's predictive-loss table (11 Dec 2026).

code/golden_eval.py isolates the cache (system B), the arithmetic without cache quantization
(C) and the built design (D). The bit-exact golden model cannot switch its FP4 weights or its
int8 activations off separately, so the two missing rows are computed in the fp32 PyTorch model
(code/tinyllama.py), on the token histories golden_eval.py used:

  W    FP4 E2M1 weights: the accelerator's own converter (llama/fp4/convert.py, quantize()),
       dequantized, RMSNorm gains folded as in the ROM; fp32 activations; exact cache.
  Aq   fp32 weights; activations rounded to int8 with one power-of-two scale per vector at the
       points where the accelerator quantizes (x before QKV and before W1/W3, attention output
       before WO, SwiGLU output before W2, final vector before the classifier, queries per head
       after RoPE); RMSNorm scalar from the quantized vector, as on the chip; exact cache.
  WA   both. Emulates system C except for its lookup tables and integer truncations.
  WAK  both, plus the int8 cache in the accelerator's format (kept quantized, current row
       included). Emulates system D likewise.
  K    int8 cache only (system B again, as a check of this script against the saved result).

Softmax and SiLU are exact here. The golden model's 2^(i/256) tables, its dropped softmax
weights below 2^-16 and its truncating exponent-alignment shifts are not emulated. WA and WAK
are therefore compared with fresh golden-model runs (build/fp4_eval tf, 16-bit and 8-bit cache)
on the same tokens; that comparison is the validation of the emulation and is saved with the
results. Nothing here is bit-exact with the hardware; the bit-exact rows remain C and D.

usage: decomp_eval.py <tag> [--convert PATH] [--threads 2]
       tag = natlong | model  (reads results/fpga_golden/tokens_<tag>.npy)
writes results/fpga/decomp_<tag>.json
"""
import argparse
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time

sys.dont_write_bytecode = True
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(f"{HERE}/../..")
sys.path.insert(0, f"{ROOT}/code")
import quant                                    # noqa: E402
from tinyllama import TinyLlama, dist_metrics   # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("tag")
ap.add_argument("--convert", default=f"{ROOT}/fpga/llama/fp4/convert.py")
ap.add_argument("--threads", type=int, default=2)
a = ap.parse_args()
torch.set_num_threads(a.threads)
t_start = time.time()
CK = f"{ROOT}/third_party/stories260K/stories260K.bin"
EXE = f"{ROOT}/build/fp4_eval"
toks = torch.tensor(np.load(f"{ROOT}/results/fpga_golden/tokens_{a.tag}.npy").astype(np.int64))
N, T = toks.shape
tgt = torch.cat([toks[:, 1:], torch.zeros(N, 1, dtype=torch.long)], 1)

# ---------------------------------------------------------------- FP4 weights, dequantized
spec = importlib.util.spec_from_file_location("fp4_convert", a.convert)
cv = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cv)
w64 = cv.load(CK)
relerr = {}


def deq(W, name):
    """FP4 E2M1 codes and block scales of convert.quantize() back to real weights."""
    codes, scales, base = cv.quantize(W)
    sign = np.where(codes & 8, -1.0, 1.0)
    bs = (scales & 15).astype(np.float64) * 2.0 ** (scales >> 4).astype(np.float64) * np.float64(base)
    Wq = sign * cv.E2M1[codes & 7] * np.repeat(bs, 16, axis=1)
    relerr.setdefault(name, []).append(float(((Wq - W) ** 2).sum() / (W ** 2).sum()))
    return Wq


def build(quantize):
    """TinyLlama with RMSNorm gains folded into the following weights (as in the ROM);
    quantize=False keeps the folded weights exact (check of the folding)."""
    m = TinyLlama(CK)
    f = (lambda W, n: deq(W, n)) if quantize else (lambda W, n: W)
    t = lambda x: torch.tensor(np.ascontiguousarray(x), dtype=torch.float32)
    for l in range(cv.NL):
        ga, gf = w64["rms_att"][l], w64["rms_ffn"][l]
        m.wq[l] = t(f(w64["wq"][l] * ga, "wq")); m.wk[l] = t(f(w64["wk"][l] * ga, "wk"))
        m.wv[l] = t(f(w64["wv"][l] * ga, "wv")); m.wo[l] = t(f(w64["wo"][l], "wo"))
        w1 = np.zeros((cv.HIDP, cv.DIM)); w1[:cv.HID] = w64["w1"][l] * gf
        w3 = np.zeros((cv.HIDP, cv.DIM)); w3[:cv.HID] = w64["w3"][l] * gf
        w2 = np.zeros((cv.DIM, cv.HIDP)); w2[:, :cv.HID] = w64["w2"][l]
        m.w1[l] = t(f(w1, "w1")[:cv.HID]); m.w3[l] = t(f(w3, "w3")[:cv.HID]); m.w2[l] = t(f(w2, "w2")[:, :cv.HID])
        m.rms_att[l] = 1.0; m.rms_ffn[l] = 1.0
    m.emb = t(f(w64["emb"], "emb"))      # embedding = classifier, final gain stays on the activations
    return m


m_ref = TinyLlama(CK)
m_fold = build(False)
m_fp4 = build(True)


def qvec(x):
    """int8, one power-of-two scale for the whole vector (the accelerator's quant())"""
    return quant.q_pow2(x.unsqueeze(-2), 8, x.shape[-1]).squeeze(-2)


@torch.no_grad()
def fwd(m, tk, act=False, cache_bits=None):
    B, Tn = tk.shape
    x = m.emb[tk]

    def norm(x, g):
        if act:
            x = qvec(x)
        return g * (x / torch.sqrt((x * x).mean(-1, keepdim=True) + 1e-5))

    for l in range(m.L):
        xb = norm(x, m.rms_att[l])
        q = m._rope((xb @ m.wq[l].T).view(B, Tn, m.H, m.hs), Tn)
        k = m._rope((xb @ m.wk[l].T).view(B, Tn, m.KVH, m.hs), Tn)
        v = (xb @ m.wv[l].T).view(B, Tn, m.KVH, m.hs)
        if act:
            q = quant.q_pow2(q, 8, m.hs)
        if cache_bits:
            k = quant.q_pow2(k, cache_bits, m.hs); v = quant.q_pow2(v, cache_bits, m.hs)
        at = m._attend(q, k, v, k, v)
        x = x + (qvec(at) if act else at) @ m.wo[l].T
        xb = norm(x, m.rms_ffn[l])
        h = torch.nn.functional.silu(xb @ m.w1[l].T) * (xb @ m.w3[l].T)
        x = x + (qvec(h) if act else h) @ m.w2[l].T
    rsf = 1.0 / torch.sqrt((x * x).mean(-1, keepdim=True) + 1e-5)   # from the unquantized x, as fp4_eval exports it
    o = x * m.rms_final
    return ((qvec(o) if act else o) @ m.emb.T) * rsf


SYS = {"W_fp4_weights_only": (m_fp4, False, None), "Aq_int8_activations_only": (m_ref, True, None),
       "WA_emulated_C": (m_fp4, True, None), "WAK_emulated_D": (m_fp4, True, 8),
       "K_int8_cache_only": (m_ref, False, 8)}
KEYS = ("kl", "tv", "agree", "dll")
ref, fold_diff = [], 0.0
logits = {s: [] for s in ("WA_emulated_C", "WAK_emulated_D")}
vsA = {s: {k: [] for k in KEYS} for s in SYS}
for s0 in range(0, N, 32):
    tk = toks[s0:s0 + 32]
    lr = fwd(m_ref, tk)
    if s0 == 0:
        fold_diff = float((fwd(m_fold, tk) - lr).abs().max())
        clean_diff = float((m_ref.clean_pass(tk)["logits"] - lr).abs().max())
    ref.append(lr)
    for s, (mm, act, cb) in SYS.items():
        lq = fwd(mm, tk, act, cb)
        d = dist_metrics(lr, lq, tgt[s0:s0 + 32])
        for k in KEYS:
            vsA[s][k].append(d[k].numpy().astype(np.float32))
        if s in logits:
            logits[s].append(lq)
ref = torch.cat(ref, 0)
logits = {s: torch.cat(v, 0) for s, v in logits.items()}
vsA = {s: {k: np.concatenate(v, 0) for k, v in d.items()} for s, d in vsA.items()}
print(f"fp32 passes done ({time.time() - t_start:.0f}s); folding check {fold_diff:.2e}, forward vs clean_pass {clean_diff:.2e}", flush=True)

# ---------------------------------------------------------------- golden model, same tokens
tmp = tempfile.mkdtemp(prefix="decomp_")
toks.numpy().astype("<i4").tofile(f"{tmp}/t.i32")
procs = {kv: subprocess.Popen([EXE, "tf", f"{tmp}/t.i32", str(N), str(T), str(T), f"{tmp}/k{kv}", str(kv), str(kv)],
                              stdout=subprocess.PIPE, text=True) for kv in (16, 8)}
gold = {}
for kv, p in procs.items():
    out = p.communicate()[0].strip()
    assert p.returncode == 0, out
    print(out, flush=True)
    gold[kv] = torch.tensor(np.fromfile(f"{tmp}/k{kv}.logits", dtype="<f4").reshape(N, T, 512))
shutil.rmtree(tmp)

rng = np.random.default_rng(0)


def ci(x):       # x [N, T-1] -> mean and 95% interval over resampled sequences (as golden_eval.py)
    s = x.mean(1)
    bs = np.array([s[rng.integers(0, len(s), len(s))].mean() for _ in range(2000)])
    return [float(s.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


def summ(d):
    return {k: ci(np.asarray(d[k])[:, :T - 1]) for k in KEYS}


def met(lp, lq):   # in chunks of sequences: dist_metrics works in float64
    out = {k: [] for k in KEYS}
    for s0 in range(0, N, 32):
        d = dist_metrics(lp[s0:s0 + 32], lq[s0:s0 + 32], tgt[s0:s0 + 32])
        for k in KEYS:
            out[k].append(d[k].numpy().astype(np.float32))
    return {k: np.concatenate(v, 0) for k, v in out.items()}


res = {"vs_fp32_reference": {s: summ(d) for s, d in vsA.items()}}
res["vs_fp32_reference"]["golden_C_k16_v16"] = summ(met(ref, gold[16]))
res["vs_fp32_reference"]["golden_D_k8_v8"] = summ(met(ref, gold[8]))
res["validation"] = {
    "golden_C_vs_WA_emulated_C": summ(met(gold[16], logits["WA_emulated_C"])),
    "golden_D_vs_WAK_emulated_D": summ(met(gold[8], logits["WAK_emulated_D"])),
    "golden_C_vs_golden_D": summ(met(gold[16], gold[8])),
}
saved = json.load(open(f"{ROOT}/results/fpga_golden/summary_{a.tag}.json"))["summary"]
res["checks"] = {
    "folded_unquantized_weights_max_abs_logit_diff": fold_diff,
    "forward_vs_clean_pass_max_abs_logit_diff": clean_diff,
    "saved_B_fp32_int8_kl": saved["B_fp32_int8"]["kl"][0],
    "saved_C_kl": saved["D_fp4_k16_v16"]["kl"][0],
    "saved_D_kl": saved["D_fp4_k8_v8"]["kl"][0],
    "saved_D_vs_C_kl": saved["DvsC_fp4_k8_v8"]["kl"][0],
    "fp4_weight_relative_squared_error": {k: float(np.mean(v)) for k, v in relerr.items()},
}
res["meta"] = {"tag": a.tag, "n_seq": N, "T": T, "scored_positions": [0, T - 2], "threads": a.threads,
               "convert_py": os.path.abspath(a.convert), "runtime_s": round(time.time() - t_start, 1),
               "note": "fp32 PyTorch emulation; exact softmax and SiLU; not bit-exact with the hardware"}
json.dump(res, open(f"{HERE}/decomp_{a.tag}.json", "w"), indent=1)
f = lambda t: f"{t[0]:.4g} [{t[1]:.4g}, {t[2]:.4g}]"
for sec in ("vs_fp32_reference", "validation"):
    print(f"\n{sec}: {N} sequences x {T} positions\n{'system':30s} {'KL bits':>28s} {'TV':>26s} {'argmax agreement':>26s}")
    for k, d in res[sec].items():
        print(f"{k:30s} {f(d['kl']):>28s} {f(d['tv']):>26s} {f(d['agree']):>26s}")
print("\nchecks:", json.dumps(res["checks"], indent=1))
print(f"runtime {res['meta']['runtime_s']} s")
