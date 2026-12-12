"""Isolate the cache from the rest of the FPGA numerics, and sweep the cache precision inside
the FPGA golden model.

Four systems on identical token histories (teacher forcing, 256 positions = the on-chip cache):
  A  fp32 weights and activations, exact cache            (llama2.c reference, PyTorch)
  B  fp32 weights and activations, FPGA-format int-b cache (PyTorch; cache kept quantized,
     the current row is quantized before it is read, as on the chip)
  C  FP4 weights, int8 activations, 16-bit cache           (golden model, instrumented)
  D  FP4 weights, int8 activations, int-b cache            (golden model; b = 8 is the hardware)
Every system is compared with A, and D also with C (same arithmetic, only the cache changes).

usage: golden_eval.py <ckpt> <population.npy | greedy> <tag> <n_seq> [--jobs J]
"""
import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

import quant
from tinyllama import TinyLlama, dist_metrics

ap = argparse.ArgumentParser()
ap.add_argument("ckpt"); ap.add_argument("population"); ap.add_argument("tag"); ap.add_argument("n", type=int)
ap.add_argument("--jobs", type=int, default=4)
ap.add_argument("--prompt_len", type=int, default=8)
ap.add_argument("--src", default="../../data/natlong_eval.npy")
a = ap.parse_args()
torch.set_num_threads(3)
T = 256
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = f"{HERE}/../../results/fpga_golden"; TMP = f"{HERE}/../../build/golden_tmp"
os.makedirs(OUT, exist_ok=True); os.makedirs(TMP, exist_ok=True)
EXE = f"{HERE}/../../build/fp4_eval"

m = TinyLlama(a.ckpt)
if a.population == "greedy":
    # the repository's quality metric: fp32 greedy continuations of short prompts
    pr = torch.tensor(np.load(a.src)[-a.n:, :a.prompt_len])       # stories not used elsewhere
    toks = m.sample(a.n, T, prompts=pr, greedy=True)
    first_gen = a.prompt_len - 1                                   # first position whose output is generated
else:
    toks = torch.tensor(np.load(a.population)[:a.n, :T])
    first_gen = 0
N = len(toks)
tok_path = f"{TMP}/{a.tag}.i32"
toks.numpy().astype("<i4").tofile(tok_path)
np.save(f"{OUT}/tokens_{a.tag}.npy", toks.numpy().astype(np.int16))

# ---- A: reference, and B: fp32 model with the FPGA-format cache (metrics per batch: memory)
KEYS = ("kl", "tv", "agree", "dll", "Hq")
tgt = torch.cat([toks[:, 1:], torch.zeros(N, 1, dtype=torch.long)], 1)
refs = []
bits_B = (16, 12, 8, 6, 5, 4, 3, 2)
Bm = {b: {k: [] for k in KEYS} for b in bits_B}
for s in range(0, N, 32):
    tk = toks[s:s + 32]
    c = m.clean_pass(tk)
    refs.append(c["logits"])
    for b in bits_B:
        f, _, _ = quant.make(f"pow2:{b}:g8")
        lq = m.test_pass(tk, c, f, f, mode="maintained", quantize_current=True)["logits"]
        d = dist_metrics(c["logits"], lq, tgt[s:s + 32])
        for k in KEYS:
            Bm[b][k].append(d[k].numpy().astype(np.float32))
    del c
ref = torch.cat(refs, 0)
del refs


def metrics(lp, lq):
    d = dist_metrics(lp, lq, tgt)
    return {k: d[k].numpy().astype(np.float32) for k in KEYS}


res = {}
for b in bits_B:
    res[f"B_fp32_int{b}"] = {k: np.concatenate(v, 0) for k, v in Bm[b].items()}
del Bm
print("fp32 passes done", flush=True)

# ---- C, D: golden model
settings = [(16, 16), (20, 20), (12, 12), (8, 8), (6, 6), (5, 5), (4, 4), (3, 3), (2, 2),
            (4, 16), (16, 4), (2, 16), (16, 2), (8, 16), (16, 8), (6, 16), (16, 6), (3, 16), (16, 3),
            (5, 16), (16, 5), (8, 4), (8, 3), (8, 2), (6, 4), (6, 3), (6, 8), (24, 24)]


def run(kv):
    kb, vb = kv
    pre = f"{TMP}/{a.tag}_k{kb}_v{vb}"
    args = [EXE, "tf", tok_path, str(N), str(T), str(T), pre, str(kb), str(vb)]
    if kv == (8, 8):
        args.append("dump")
    out = subprocess.run(args, capture_output=True, text=True)
    assert out.returncode == 0, out.stderr + out.stdout
    return kv, out.stdout.strip()


with ThreadPoolExecutor(a.jobs) as ex:
    for kv, msg in ex.map(run, settings):
        print(msg, flush=True)


def load(kb, vb):
    return torch.tensor(np.fromfile(f"{TMP}/{a.tag}_k{kb}_v{vb}.logits", dtype="<f4").reshape(N, T, 512))


g16 = load(16, 16)
argmax = {}
for kb, vb in settings:
    lg = load(kb, vb)
    nm = f"k{kb}_v{vb}"
    res[f"D_fp4_{nm}"] = metrics(ref, lg)                     # against the fp32 reference
    r2 = metrics(g16, lg)                                     # against the same model with a 16-bit cache
    res[f"DvsC_fp4_{nm}"] = r2
    argmax[nm] = np.fromfile(f"{TMP}/{a.tag}_k{kb}_v{vb}.argmax", dtype="<i4").reshape(N, T).astype(np.int16)
    if (kb, vb) not in ((8, 8), (16, 16)):
        os.remove(f"{TMP}/{a.tag}_k{kb}_v{vb}.logits")
refm = dist_metrics(ref, ref, tgt)
flat = {f"{k}__{mk}": v for k, d in res.items() for mk, v in d.items()}
np.savez_compressed(f"{OUT}/metrics_{a.tag}.npz", Hp=refm["Hp"].numpy().astype(np.float32),
                    nll_ref=refm["nll_p"].numpy().astype(np.float32), ref_argmax=ref.argmax(-1).numpy().astype(np.int16),
                    first_gen=first_gen, **flat, **{f"argmax__{k}": v for k, v in argmax.items()})

# ---- summary with a sequence bootstrap
rng = np.random.default_rng(0)


def ci(x):       # x [N, T'] -> mean and 95% interval over resampled sequences
    s = x.mean(1)
    bs = np.array([s[rng.integers(0, len(s), len(s))].mean() for _ in range(2000)])
    return float(s.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


summ = {}
for k, d in res.items():
    summ[k] = {mk: ci(v[:, first_gen:T - 1]) for mk, v in d.items() if mk != "Hq"}
json.dump({"n_seq": N, "T": T, "first_gen": first_gen, "population": a.population, "summary": summ},
          open(f"{OUT}/summary_{a.tag}.json", "w"), indent=1)
print(f"\n{a.tag}: {N} sequences x {T} positions (scored positions {first_gen}..{T - 2})")
print(f"{'system':28s} {'KL bits':>26s} {'TV':>24s} {'argmax agreement':>24s}")
for k, d in summ.items():
    f = lambda t: f"{t[0]:.4g} [{t[1]:.4g}, {t[2]:.4g}]"
    print(f"{k:28s} {f(d['kl']):>26s} {f(d['tv']):>24s} {f(d['agree']):>24s}")
