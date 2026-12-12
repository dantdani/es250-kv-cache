# Entropy-deficit estimator: audit and Monte Carlo validation

Audited: `vasicek`, `gauss_ref`, `negentropy` in `es250_project/code/cache_stats.py` ("impl"). Numbers are derived
from `results/estimator_validation/{summary.csv, raw/}` (written by `code/estimator_validation.py`) by
`results/estimator_validation/analyze.py`. J in bits; **mb = 10⁻³ bit**; "±" = one Monte Carlo standard error (SE).

## 1. Implementation as audited

- **Formula.** z = (x − mean)/sd (ddof 0; float32 values cast to float64), sorted;
  H_V = (1/n) Σ ln[(n/2m)(z_(i+m) − z_(i−m))] nats, indices clamped to [1, n], m = max(2, round(√n)) (111 at n = 12,288).
- **Reference.** Ĵ = (ref − H_V)/ln 2; ref = mean H_V of 8 columns of standardized N(0,1) draws of the same n
  (seed 12345): one Monte Carlo draw, a fixed offset common to all channels of equal n.
- **Ties.** Spacings are floored at 1e-30. A zero-width window (2m+1 equal values; m+1 at either end) contributes
  ln(1e-30·n/2m) = −65.1 nats at n = 12,288, so Ĵ ≈ 93.9 bit × (fraction of zero-width windows): finite, and set by
  the arbitrary floor. First-layer values of 7–39 bit are this artefact (a differential-entropy estimator on a
  source with atoms), not measurements.
- **Sign.** Negative Ĵ are kept in medians and means; clipping at 0 occurs in three aggregates, not one:
  `J_effective`, the Shannon-lower-bound rate, `bench[...]["J_mean"]`.
- **Sample sizes.** 12,288 (48 × 256) for 12 models; 204,400 (400 × 511) for the small model; 8 groups of n/8.

## 2. Validation design

257 configurations, 40–200 replicates; eight estimators on identical samples: impl, Vasicek (m, m/2, 2m), Ebrahimi,
kNN (k = 4), Gaussian KDE, histogram. "raw" uses the exact Gaussian entropy; "cal" subtracts the mean raw estimate
on i.i.d. Gaussian samples of the same n (SE propagated). Calibrated Ebrahimi is identical to calibrated Vasicek;
impl is calibrated Vasicek plus the reference offset (§4). Best alternative by RMSE on the small-J sources:
calibrated KDE (RMS RMSE 1.4 mb against 3.7 mb for impl).

## 3. Results

**3.1 i.i.d. sources (Fig. 1–3).** Table 1: impl on Gaussian samples (true J = 0), mb.

| n | replicates | sd of one estimate | mean (= reference offset) | offset / SE | sd/√8 |
|---|---|---|---|---|---|
| 1,536 | 200 | 9.16 | +1.47 ± 0.65 | +2.3 | 3.24 |
| 12,288 | 200 | 2.91 | −0.06 ± 0.21 | −0.3 | 1.03 |
| 131,072 | 100 | 0.76 | −0.32 ± 0.08 | −4.2 | 0.27 |
| 204,800 | 100 | 0.71 | −0.18 ± 0.07 | −2.5 | 0.25 |

The sd scales as n^−0.54 (Gaussian) and n^−0.49 (t10) (six n; approximate SE 0.015). The bias depends on the shape
of the density: negative for heavy tails, positive for light tails and mixtures. For Student-t sources it shrinks
about 2.5× from n = 12,288 to 131,072 while the sd shrinks 3.2–3.8×: the error becomes bias-dominated. At
n = 12,288: t7 (J = 30.0 mb) −10.8 ± 0.4; t5 (67.6) −15.3 ± 0.7; Laplace (104.4) −6.1 ± 0.5; uniform (254.6)
+14.3 ± 0.4; t3 −35 ± 5 with sd 66 (inconclusive).

**3.2 Resolution at small J.** Table 2, mb.

| source | true J | impl mean, n=12,288 | impl bias | impl sd | KDE-cal bias | KDE-cal sd | impl bias, n=131,072 | KDE-cal bias, n=131,072 |
|---|---|---|---|---|---|---|---|---|
| t30 | 1.3 | −1.7 | −3.0 ± 0.2 | 3.4 | +0.3 ± 0.1 | 0.8 | −1.2 ± 0.1 | +0.02 ± 0.02 |
| gg1.7 | 4.2 | +3.2 | −1.0 ± 0.2 | 3.2 | +0.3 ± 0.1 | 1.2 | −0.6 ± 0.1 | +0.07 ± 0.03 |
| t15 | 5.5 | +0.7 | −4.9 ± 0.3 | 3.6 | +0.5 ± 0.1 | 1.7 | −2.0 ± 0.1 | +0.17 ± 0.05 |
| gg2.5 | 6.3 | +7.3 | +1.0 ± 0.2 | 3.1 | −0.3 ± 0.1 | 1.2 | +0.1 ± 0.1 | −0.05 ± 0.04 |
| t10 | 13.3 | +5.8 | −7.5 ± 0.3 | 4.2 | +1.2 ± 0.2 | 2.7 | −2.9 ± 0.1 | +0.22 ± 0.08 |
| mix1.0 | 14.1 | +14.8 | +0.7 ± 0.2 | 3.3 | −0.5 ± 0.1 | 1.7 | +0.0 ± 0.1 | −0.04 ± 0.06 |
| gg1.5 | 14.2 | +12.4 | −1.8 ± 0.3 | 3.6 | +0.7 ± 0.2 | 2.2 | −0.8 ± 0.1 | +0.10 ± 0.07 |
| gg3.0 | 18.7 | +20.6 | +1.9 ± 0.2 | 3.1 | −0.5 ± 0.1 | 1.9 | +0.3 ± 0.1 | −0.21 ± 0.06 |

No impl bias at n = 12,288 is within 2 SE of zero (|bias|/SE 3.2–25); at 131,072 only gg2.5 and mix1.0 are.
KDE-cal biases at 12,288 are also outside 2 SE but at most 1.2 mb. With impl, t30 has a negative mean and t15
reads 0.7 ± 3.6 mb (mean ± sd), like a Gaussian (−0.1 ± 2.9). At the group size n = 1,536: t10 −13.1 ± 0.8,
gg3.0 +7.3 ± 0.7.

**3.3 Correlated sampling and per-sequence offsets (Fig. 4).** Table 3: impl bias (mb), Gaussian marginal, J = 0.

| sequences × tokens | n | AR(1) ρ=0.75 | ρ=0.9 | ρ=0.95 | KDE-cal, ρ=0.95 | offset, ICC 0.3 | ICC 0.5 |
|---|---|---|---|---|---|---|---|
| 48 × 256, all positions | 12,288 | +0.34 ± 0.19 | +2.46 ± 0.20 | +5.92 ± 0.22 | +2.47 ± 0.12 | +0.73 ± 0.22 | +3.69 ± 0.36 |
| 400 × 512, all | 204,800 | −0.13 ± 0.05 | +0.15 ± 0.06 | +0.64 ± 0.06 | +0.17 ± 0.01 | – | – |
| 256 × 512, all | 131,072 | −0.07 ± 0.08 | +0.34 ± 0.08 | +0.87 ± 0.08 | +0.29 ± 0.02 | −0.05 ± 0.10 | +0.80 ± 0.14 |
| 1,024 × 512, 128 kept | 131,072 | −0.18 ± 0.10 | −0.01 ± 0.11 | −0.01 ± 0.14 | +0.09 ± 0.01 | – | – |
| 4,096 × 512, 32 kept | 131,072 | −0.25 ± 0.12 | −0.36 ± 0.13 | −0.02 ± 0.13 | +0.02 ± 0.01 | −0.19 ± 0.09 | −0.27 ± 0.10 |

Serial correlation biases Ĵ upward for every estimator (Table 5); it is a property of the sample. At 48 × 256
impl shows nothing up to ρ = 0.75. At fixed n = 131,072, keeping 32 random positions of 512 from 16× more
sequences removes the bias for impl (residual negative values are the reference offset, §4) and cuts it from 0.29
to 0.02 mb for KDE-cal; thinning and the number of sequences are not separated. With a Laplace marginal at
48 × 256 the bias moves from −4.6 ± 0.5 (ρ = 0) to +1.1 ± 1.3 (ρ = 0.95): shape and dependence biases add.
Per-sequence offsets act likewise; none is detectable at ICC 0.1 (−0.11 ± 0.19) or, by impl, with 4,096 sequences.

**3.4 Finite precision, ties, dither (Fig. 5).** Table 4: mean impl estimate (bit) for a Gaussian stored in the
given format, no dither; fraction of distinct values in parentheses. SE ≈ 0.0003 (n = 12,288), 0.0001 (131,072).

| stored as | n=12,288, mean 0 | n=12,288, mean 5 sd | n=131,072, mean 0 | n=131,072, mean 5 sd |
|---|---|---|---|---|
| float32 | −0.0002 (1.00) | −0.0002 (1.00) | −0.0004 (1.00) | −0.0002 (0.99) |
| float16 | −0.0001 (0.58) | +0.0004 (0.13) | −0.0003 (0.12) | +0.0057 (0.017) |
| bfloat16 | +0.0002 (0.15) | +0.043 (0.022) | +0.0035 (0.021) | 31.3 (0.003) |
| grid, step 0.003 sd | +0.0004 (0.14) | −0.0003 (0.14) | +0.0031 (0.017) | +0.0031 (0.017) |
| grid, step 0.01 sd | +0.0033 (0.048) | +0.0034 (0.048) | +0.049 (0.006) | +0.049 (0.006) |
| grid, step 0.03 sd | +0.041 (0.018) | +0.041 (0.018) | 30.4 (0.002) | 30.5 (0.002) |
| grid, step 0.1 sd | 31.8 (0.006) | 31.9 (0.006) | 68.5 (0.001) | 68.5 (0.001) |

float32 storage has no effect. The bias is governed by the multiplicity of values relative to the window 2m and
reaches tens of bits once windows collapse; at n = 12,288 impl stays within 0.0004 ± 0.0003 bit of zero whenever
at least 13% of the values are distinct. A channel mean far from zero coarsens the floating-point grid in sd units
(bfloat16 row; means between 0 and 5 sd were not simulated). Uniform dither of one quantum restores the Gaussian
level in all 28 dithered configurations (impl between −1.0 and +0.1 mb). kNN returns 78–984 bit whenever under
60% of the values are distinct; KDE-cal is unaffected (|mean| ≤ 0.11 mb).

**3.5 Comparison of estimators.** Table 5: n = 12,288, mb except the last column; "small J" = sources of Table 2.

| estimator | Gaussian bias, uncalibrated | small-J max abs. bias | small-J median sd | uniform bias | AR(1) ρ=0.95, 48 × 256 | grid 0.01 sd, no dither (bit) |
|---|---|---|---|---|---|---|
| impl | −0.06 (own reference) | 7.5 | 3.4 | +14.3 | +5.9 | +0.0033 |
| Vasicek m/2, cal | +4.45 | 3.2 | 2.3 | +5.9 | +4.3 | +0.0146 |
| kNN, raw | +0.31 | 1.4 | 9.3 | −0.4 | +2.8 | 960 |
| KDE, cal | +1.48 | 1.2 | 1.7 | −55.7 | +2.5 | −0.00002 |
| histogram, cal | −0.25 | 1.0 | 1.9 | −13.5 | +2.5 | +0.0011 |

No estimator dominates: halving m halves the spacing estimator's bias but raises its sensitivity to ties; kNN is
least biased over all shapes but has three times the sd and fails with ties; KDE and the histogram are best on
smooth small-J sources and fail on densities with edges. Without a Gaussian reference Vasicek is biased by
−3.3 mb at n = 12,288.

## 4. Offset of the 8-column reference

The mean of impl on Gaussian samples (Table 1) is the offset of the project's reference at that n. It differs from
zero by more than 2 SE at n = 1,536, 131,072 and 204,800. At n = 12,288 the i.i.d. configuration gives
−0.06 ± 0.21 mb; pooling the 13 configurations at that n with i.i.d. Gaussian samples (1,500 replicates) gives
−0.27 ± 0.07 mb, with marginal heterogeneity (χ² = 21.2, 12 d.o.f., p = 0.05), so that value is not secure. All
offsets have the size expected of an 8-column mean (|offset| ≤ 1.2 sd/√8): at most about 0.5 mb for n ≥ 12,288 and
about 1.5 mb for the 1,536-sample groups. It is small against §3.1–3.3 but common to every channel, so it does
not average out (67% of Gaussian estimates negative at n = 131,072). n = 204,400 and 25,550 were not simulated.

## 5. Consequences for the project's numbers

- **Per channel.** n = 12,288: sd 2.9–4.2 mb, shape bias −7.5 to +1.9 mb for J ≤ 19 mb; a J below about 0.01 bit
  cannot be distinguished from zero (t10, true 13.3 mb, reads 5.8 ± 4.2). n = 131,072–204,800: sd 0.6–1.2 mb, bias
  −2.9 to +0.3 mb; limit about 0.004 bit.
- **Median over N channels.** The sd averages (about 1.25 sd/√N for independent errors: 0.13 mb for N = 1,000 at
  n = 12,288; independence across channels sharing sequences was not tested). The bias does not.
- **Systematic floor.** n = 12,288: shape bias (−7.5 to +1.9 mb; −10.8 at J = 30 mb), dependence bias (+2.5 to
  +5.9 mb for ρ = 0.9–0.95; +3.7 at ICC 0.5), reference offset (≤ 0.5 mb), of mixed sign: about ±0.005–0.01 bit.
  Near n = 200,000: about ±0.003 bit (t10 −2.6 mb; ρ = 0.95 +0.6 mb).
- **Claims to reword.** (i) Medians of 0.005–0.03 bit at n = 12,288 carry a systematic uncertainty of about
  ±0.005–0.01 bit and are neither lower nor upper bounds: 0.006 bit is read both from a Gaussian AR(1) source with
  ρ = 0.95 (true J = 0) and from t10 (true 0.013); t7 (true 0.030) reads 0.019. (ii) Differences below about
  0.01 bit between medians are not interpretable, nor are comparisons between n = 12,288 and 204,400, where the
  Student-t bias is about 3× smaller. (iii) Negative estimates are expected (46.5% of Gaussian replicates at
  n = 12,288); averages of clipped estimates have a positive floor (mean of max(Ĵ, 0) at J = 0: 1.1 mb at
  n = 12,288, 4.4 mb at 1,536). (iv) The 8-group intervals describe scatter at n/8, where the bias differs
  (t10: −13.1 against −7.5 mb), not the systematic error. (v) Convergence in n does not establish an unbiased
  limit: the t10 estimate drifts 0.2 → 5.8 → 10.4 → 10.8 mb over n = 1,536 → 12,288 → 131,072 → 204,800 (true
  13.3). (vi) Channels with atoms are not estimable in bits; whether a retained channel is in the biased regime of
  Table 4 depends on the cache dtype and |mean|/sd.

## 6. Limitations of this validation

- 40–200 replicates: impl biases below about 0.5 mb (2 SE) at n = 12,288 are unresolved. cal rows at one n share
  one calibration constant; the heterogeneity in §4 is unexplained.
- n = 204,400 and 25,550 were replaced by 204,800 and 24,576.
- Sources are symmetric: no skewed densities, no atoms mixed with a continuous part, no non-stationary sequences.
  Dependence is AR(1) or a per-sequence offset, never both.
- No aggregate was simulated: medians over heterogeneous, mutually dependent channels, group intervals and clipped
  means are inferred in §5 from single-channel bias and sd.
- Rounding: Gaussian samples, means 0 and 5 sd, dither of one quantum; the 13% figure is specific to these.
  KDE, histogram and kNN were each run with one tuning.

Files: `results/estimator_validation/tables/*.csv`, `figures/fig1`–`fig5` (.pdf, .png), `numbers.tex`.
