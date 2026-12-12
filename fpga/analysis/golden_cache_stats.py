"""What the FPGA's cache actually stores: statistics of the golden model's cache writes.

Reads the dump made by `fp4_eval tf ... 8 8 dump` (build/golden_tmp/<tag>_k8_v8.*):
  kf, vf  float32 [N, T, 5, 32]  values handed to the cache quantizer (keys after RoPE)
  kq, vq  int32   [N, T, 5, 32]  int8 codes
  ke, ve  int8    [N, T, 5, 4]   power-of-two exponents, one per kv head
and writes results/fpga_golden/cache_dump_stats.npz and .json.

usage: golden_cache_stats.py <tag> <n_seq>
"""
import json
import os
import sys

import numpy as np
from scipy import stats

tag, N = sys.argv[1], int(sys.argv[2])
HERE = os.path.dirname(os.path.abspath(__file__))
TMP, OUT = f"{HERE}/../../build/golden_tmp", f"{HERE}/../../results/fpga_golden"
T, L = 256, 5
ld = lambda ext, dt, w: np.fromfile(f"{TMP}/{tag}_k8_v8.{ext}", dtype=dt).reshape(N, T, L, w)
kf, vf, kq, vq = ld("kf", "<f4", 32), ld("vf", "<f4", 32), ld("kq", "<i4", 32), ld("vq", "<i4", 32)
ke, ve = ld("ke", "i1", 4), ld("ve", "i1", 4)
toks = np.load(f"{OUT}/tokens_{tag}.npy")[:N, :T]


def H(c):
    c = c[c > 0].astype(np.float64); p = c / c.sum()
    return float(-(p * np.log2(p)).sum())


res = {"n_seq": N, "T": T}
out = {"n_seq": N}
for nm, q, e, f in (("k", kq, ke, kf), ("v", vq, ve, vf)):
    hist = np.bincount((q + 127).ravel(), minlength=255)
    out[f"{nm}hist"] = hist
    # per-channel code entropy (channel = layer x 32 coordinates), and per-group exponent entropy
    Hc = [H(np.bincount(q[:, :, l, j].ravel() + 127, minlength=255)) for l in range(L) for j in range(32)]
    He = [H(np.bincount(e[:, :, l, g].ravel().astype(np.int64) + 128, minlength=256)) for l in range(L) for g in range(4)]
    ev, ec = np.unique(e.ravel(), return_counts=True)
    out[f"{nm}e_vals"], out[f"{nm}e_counts"] = ev.astype(np.int64), ec
    out[f"H_{nm}q"], out[f"H_{nm}e"] = float(np.mean(Hc)), float(np.mean(He))
    scale = np.repeat(2.0 ** e.astype(np.float64), 8, axis=-1)
    err = f.astype(np.float64) - q * scale
    u = err / scale                                           # error in units of the step
    var_c = f.astype(np.float64).reshape(-1, L * 32).var(0)
    d = f.astype(np.float64).reshape(-1, L * 32)
    z = (d - d.mean(0)) / np.sqrt(var_c)
    res[nm] = {
        "code_entropy_bits": float(np.mean(Hc)), "exponent_entropy_bits": float(np.mean(He)),
        "entropy_coded_bits_per_element": float(np.mean(Hc) + np.mean(He) / 8), "stored_bits_per_element": 9.0,
        "pooled_code_entropy_bits": H(hist), "codes_used_of_255": int((hist > 0).sum()),
        "fraction_zero_code": float(hist[127] / hist.sum()), "fraction_saturated_127": float((hist[0] + hist[254]) / hist.sum()),
        "mean_abs_code": float(np.abs(q).mean()),
        "error_var_in_steps": float(u.var()), "uniform_error_var": 1 / 12,
        "rel_mse_vs_second_moment": float((err ** 2).sum() / (f.astype(np.float64) ** 2).sum()),
        "mse_over_mean_channel_variance": float((err ** 2).mean() / var_c.mean()),
        "exponent_range": [int(ev.min()), int(ev.max())],
        "excess_kurtosis_median": float(np.median((z ** 4).mean(0) - 3)),
        "excess_kurtosis_p5_p95": [float(np.percentile((z ** 4).mean(0) - 3, 5)), float(np.percentile((z ** 4).mean(0) - 3, 95))],
        "channel_variance_median": float(np.median(var_c)),
    }
    out[f"{nm}_var"] = var_c
    out[f"{nm}_exkurt"] = (z ** 4).mean(0) - 3
# is the stored layer-0 value row one-to-one in the token? (rows: 32 codes + 4 exponents)
row = np.concatenate([vq[:, :, 0].reshape(-1, 32), ve[:, :, 0].reshape(-1, 4).astype(np.int32)], 1)
tk = toks.reshape(-1)
by_tok = {}
for t in np.unique(tk):
    r = np.unique(row[tk == t], axis=0)
    by_tok[int(t)] = r
one_row_per_token = all(len(r) == 1 for r in by_tok.values())
allrows = np.concatenate([r[:1] for r in by_tok.values()], 0)
res["layer0_value_rows"] = {"tokens_seen": len(by_tok), "each_token_has_one_row": bool(one_row_per_token),
                            "distinct_rows": int(len(np.unique(allrows, axis=0)))}
np.savez_compressed(f"{OUT}/cache_dump_stats.npz", **out)
json.dump(res, open(f"{OUT}/cache_dump_stats.json", "w"), indent=1)
for nm in ("k", "v"):
    r = res[nm]
    print(f"{'keys' if nm == 'k' else 'values':6s}: code entropy {r['code_entropy_bits']:.2f} bit (pooled {r['pooled_code_entropy_bits']:.2f}), exponent entropy {r['exponent_entropy_bits']:.2f} bit "
          f"-> {r['entropy_coded_bits_per_element']:.2f} bit/element against 9 stored; zero codes {100 * r['fraction_zero_code']:.1f}%, |code|=127: {100 * r['fraction_saturated_127']:.2f}%, "
          f"error variance {r['error_var_in_steps']:.4f} steps^2 (uniform: 0.0833), MSE/mean channel variance {r['mse_over_mean_channel_variance']:.2e}")
print("layer-0 value rows:", res["layer0_value_rows"])
