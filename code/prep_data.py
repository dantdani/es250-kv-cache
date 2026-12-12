"""Build the evaluation populations for stories260K and check the PyTorch model against run.c.

Populations (all sequences have BOS at position 0 and length T):
  nat   : windows of the TinyStories validation token stream (stories concatenated, each starting
          with BOS, as in llama2.c's training stream). Windows start at a story start and do not
          overlap. Split by story order into calibration and evaluation sets (disjoint stories).
  model : ancestral samples from the fp32 reference model at temperature 1.

usage: prep_data.py <ckpt> <stories_tokens.bin> <ref_out_dir> <out_dir>
"""
import struct
import sys

import numpy as np
import torch

from tinyllama import TinyLlama

ckpt, stories_bin, ref_dir, out = sys.argv[1:5]
T = 512
torch.manual_seed(0)
m = TinyLlama(ckpt, dtype=torch.float64)
print(f"model dim={m.dim} hidden={m.hidden} L={m.L} H={m.H} KVH={m.KVH} vocab={m.vocab} seq={m.seq}")

# ---- 1. agreement with run.c (fp32) on the dumped reference cases
worst = 0.0
for case in ["s260K"] + [f"tok/c260_{i}" for i in range(2, 8)]:
    pr = np.fromfile(f"{ref_dir}/{case}.prompt", dtype="<i4")
    am = np.fromfile(f"{ref_dir}/{case}.argmax", dtype="<i4")
    lg = np.fromfile(f"{ref_dir}/{case}.logits", dtype="<f4").reshape(len(am), m.vocab)
    toks = list(pr)                       # teacher forcing on run.c's own greedy output
    for p in range(len(pr) - 1, len(am) - 1):
        toks.append(int(am[p]))
    toks = torch.tensor(toks[:len(am)])[None]
    mine = m.clean_pass(toks)["logits"][0].numpy()
    d = np.abs(mine - lg).max()
    worst = max(worst, d)
    print(f"  {case:12s} positions={len(am):3d} max|logit - run.c|={d:.2e} argmax equal={(mine.argmax(-1) == am).mean():.4f}")
print(f"max logit difference to run.c over all cases: {worst:.2e}")
assert worst < 1e-3

# ---- 2. natural-text windows
raw = np.fromfile(stories_bin, dtype="<i4")
n = int(raw[0]); o = 1; stories = []
for _ in range(n):
    ln = int(raw[o]); stories.append(raw[o + 1:o + 1 + ln]); o += 1 + ln
lens = np.array([len(s) for s in stories])
print(f"stories={n} tokens={lens.sum()} length quantiles 5/50/95% = {np.percentile(lens, [5, 50, 95])}")
assert all(s[0] == 1 for s in stories)
windows, story_of = [], []
i = 0
while i < n:
    buf = []; j = i
    while len(buf) < T and j < n:
        buf.extend(stories[j].tolist()); j += 1
    if len(buf) < T:
        break
    windows.append(buf[:T]); story_of.append(i)
    i = j                                  # next window starts at the next unused story
W = np.array(windows, dtype=np.int64)
print(f"non-overlapping story-aligned windows of {T}: {len(W)}")
ncal = 600
np.save(f"{out}/nat_calib.npy", W[:ncal])
np.save(f"{out}/nat_eval.npy", W[ncal:])
print(f"calibration windows {ncal}, evaluation windows {len(W) - ncal}")

# ---- 3. model samples
m32 = TinyLlama(ckpt, dtype=torch.float32)
S = m32.sample(1024, T, seed=1234).numpy()
np.save(f"{out}/model_eval.npy", S)
print(f"model samples {S.shape}, BOS fraction after position 0: {(S[:, 1:] == 1).mean():.4f}")
