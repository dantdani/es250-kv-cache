"""First 512 tokens of TinyStories validation stories that have at least 512 tokens (no story
boundary inside the window). Disjoint story sets for calibration and evaluation."""
import sys
import numpy as np
stories_bin, out = sys.argv[1:3]
T = 512
raw = np.fromfile(stories_bin, dtype="<i4")
n = int(raw[0]); o = 1; long = []
for _ in range(n):
    ln = int(raw[o])
    if ln >= T:
        long.append(raw[o + 1:o + 1 + T].astype(np.int64))
    o += 1 + ln
L = np.array(long)
rng = np.random.default_rng(0)
L = L[rng.permutation(len(L))]
np.save(f"{out}/natlong_calib.npy", L[:600]); np.save(f"{out}/natlong_eval.npy", L[600:])
print("long stories", len(L), "calib 600 eval", len(L) - 600, "BOS inside:", int((L[:, 1:] == 1).sum()))
