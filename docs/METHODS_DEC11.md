# Experimental methodology, runs of 11 December 2026

Scope: the runs of 11 December 2026 that the paper reports. Earlier exploratory runs (30 November
to 4 December) are not part of this repository. Results of this document: `results/stream`, `results/pred`,
`results/injectivity`, `results/coders`, `results/estimator_validation`; tables in
`results/analysis*`; job list and timings in `results/queue_remote`, `results/compute`.

## 1. Models, precision, hardware

Thirteen models: stories260K (llama2.c, laptop CPU) and twelve Hugging Face models on one
4 x H100 (80 GB) instance: SmolLM2-135M / 360M / 1.7B, TinyLlama-1.1B, Qwen2.5-0.5B / 1.5B / 7B,
Mistral-7B-v0.1, GPT-2 / medium / large / XL. Inference in float32 unless a run says otherwise
(float16 and bfloat16 appear only in the precision controls). torch 2.7.0, transformers 5.20.2
on the instance; the laptop has transformers 5.24.1. Every run writes its arguments, seeds,
package versions, a hash of its script and a hash of its token array (`manifest.json`,
`done.json`, `meta.json`).

## 2. Text sources and sampling

| Name | Source | Unit of sampling | Sequences |
|---|---|---|---|
| `wikitext2_orig` | WikiText-2 raw test, concatenated | the 48 windows of 256 tokens of the 2 December runs | 48 |
| `c4` | C4 English validation, shard 0, first 30,000 pages | first 512 tokens of a page, one window per page | 4,096 |
| `fineweb_edu` | FineWeb-Edu sample-10BT, first 30,000 rows of shard 0 | first window of a page | 4,096 |
| `wikitext2` | WikiText-2 raw, train + validation + test, split into 751 articles | non-overlapping windows, round-robin over shuffled articles | 4,096 |
| `pg19` | PG-19 test, 100 books | non-overlapping windows, round-robin over books | 4,096 |
| `generated` | the model's own samples (temperature 1, no truncation) from its start token | one sample | 1,024 |
| `syn_unigram`, `syn_uniform` | tokens drawn independently from the WikiText-2 unigram distribution / uniformly from the tokens that occur in it | one sequence | 1,024 |
| `tinystories_stream` | TinyStories validation, windows starting at a story (stories260K only) | one window | 4,096 |

Documents are tokenized without special tokens, so position 0 of a window is ordinary text.
Sequences are ordered so that the first k come from as many different documents as possible.
Only C4 and FineWeb-Edu give one sequence per document; for WikiText-2 (about 725 articles)
and PG-19 (100 books) the sequences are not independent, and every interval is computed by
resampling document groups, not sequences. Document identifiers and offsets of every sequence
are in `manifest.json`.

## 3. Cache statistics (`code/stream_stats.py`)

A channel is one coordinate (layer, key-value head, dimension) of the keys as cached (after
RoPE) or of the values. Heads, channels and layers are never pooled. One forward pass per batch
feeds all of the following.

- Moments: power sums 1 to 4 in float64 about a fixed per-channel offset, over all positions
  and separately over position 0; saved at 48, 128, 256, 512, 1,024, 2,048, 4,096 sequences.
- Dependence along tokens: autocovariance at lags 1, 2, 3, 4, 8, 16, 32, 64, 128 inside a
  sequence; variance of the per-sequence mean (design effect: that variance times T over the
  channel variance; 1 for independent tokens); covariance of 32 consecutive tokens (aligned
  blocks, the quantizer's group), saved as its eigenvalues.
- Dependence across channels: covariance of the channels of a layer on two halves of the
  documents; a PCA basis fitted on one half is evaluated on the other.
- Quantization: per channel, squared error and code histogram of twelve cache formats on the
  first 512 sequences.
- Bounded sample for entropy: for the snapshot with S sequences, min(512, 131,072 / S) positions
  of each sequence, the same positions for all channels, nested across snapshots. So the
  snapshots at 256 to 4,096 sequences all hold 131,072 values per channel, from more and more
  sequences (32 positions per sequence at 4,096). Models with more than 16,384 channels per
  source get a random 16,384 (equal share per layer, seed in the manifest); moments, dependence
  and quantization use every channel.
- Entropy deficit J = h(Gaussian of equal variance) - h(X), on standardized samples, from the
  Vasicek spacing estimator with m = round(sqrt(n)) (the estimator of the earlier runs), the
  Ebrahimi boundary-corrected version, a histogram estimator and a 4-nearest-neighbour
  estimator. Each is referred to the same estimator on standard normal samples of the same size.
  Standard errors: delete-one-group jackknife over 16 document groups.
- Checks: on the original 48 x 256 windows the new code reproduces the per-channel variances of
  2 December to 2e-6 (relative) and J to 0.001 bit (Qwen2.5-0.5B).

Estimator validation on sources with known answers: `docs/ESTIMATOR_AUDIT.md`.

Known limits. (i) The cache is a deterministic function of the tokens; J treats each channel as
a continuous scalar. Channels with fewer than 90% distinct sample values are counted as atomic
and left out (first-layer values, which depend on one token). (ii) The nearest-neighbour
estimate fails when a value repeats five or more times (identical contexts). From 17:05 UTC the
script floors neighbour distances at half a float32 step; runs finished before that (the `c4`
runs and part of `wikitext2`) have no usable nearest-neighbour column. The other three
estimators are unaffected (validation, rounding cases).

## 4. Benchmarks and what each assumes

For channel c and a format with measured distortion D_c:

- Scalar Gaussian benchmark R_G = 0.5 log2(var_c / D_c): the rate-distortion function of a
  memoryless Gaussian source of that variance, an upper bound on the scalar rate-distortion
  function of any memoryless source with that marginal variance.
- Scalar Shannon lower bound R_G - J_c: a lower bound for a memoryless source with the channel's
  marginal distribution, coded on its own. It is not a bound on coders that use memory along
  tokens, other channels, or side information such as a scale per group.
- Block benchmark: reverse water-filling on the eigenvalues of the 32-token covariance; the
  rate-distortion function of a Gaussian block source with that covariance. It accounts for
  memory inside a block only and is not a lower bound for the true source.

Rates: stored bits including per-group metadata; or first-order code entropy plus metadata.

## 5. Predictive divergence (`code/pred_stream.py`)

Reference and test always see the same tokens. One-time compression: the decode step of token c
reads the exact cache of positions < c or the cache compressed once. Main runs: 1,024 FineWeb-Edu
documents, context lengths 128 to 2,048 (1,022 for GPT-2, 2,046 for TinyLlama), 24 formats:
int:b:32 for b = 1..8, keys only and values only for b = 2, 4, 6, 8, fp16, fp8, two 4-bit float
formats, four per-token formats. Persistent compression (first 256 documents): one teacher-forced
pass in which every layer at every position reads compressed keys and values, compared with the
exact pass at all positions. Greedy generation (256 prompts of 64 tokens, 128 new tokens) with
the cache kept compressed against the exact cache. Long contexts: 100 PG-19 books, 4,096 to
16,384 tokens where the model supports it. Precision controls: the exact-cache decode step in
float16 and bfloat16 against float32, and the cache formats measured under float16 / bfloat16
inference. Metrics per context: KL(p||q) in bits, total variation, top-1 agreement, change of
the log-likelihood of the real next token. Intervals: bootstrap over sequences (1,000 draws).
Slopes of log2 KL and log2 TV against bits are fitted, not imposed (`slopes.csv`).

## 6. Token recoverability (`code/injectivity_ext.py`)

First-layer value rows over the whole vocabulary are quantized in thirteen formats; distinct
rows and collision classes are counted; the probability of a collision class and the residual
token entropy are computed under four corpora; tokens of 64 windows x 512 tokens per corpus are
read back from the actual quantized cache. GPT-2 models, whose first layer depends on position,
use `companion/injectivity_gpt2.py` at nine positions. This shows recoverability on tested text
and the collision structure of one layer; it does not prove injectivity of the whole cache map.

## 7. Coders with memory (`code/coders.py`)

Mean removal, closed-loop prediction along tokens, DCT over 32 tokens, PCA across a head, each
with an ideal static entropy coder fitted on calibration documents and evaluated on other
documents; metadata counted. Synthetic Gaussian AR(1) channels with known rate-distortion
function as a control. See `results/coders/README.md`.

## 8. Changes made while the sweep was running

Times are UTC on 11 December. None changes a definition; each affects only the runs started after it.
Statistics runs record the hash of the script they used (`code_sha256` in `manifest.json`).

| Time | Change | Runs affected |
|---|---|---|
| 17:05 | nearest-neighbour estimator: neighbour distances floored at half a float32 step | statistics runs after `c4` and part of `wikitext2` |
| 17:50 | KL/TV script: squared error accumulated in float32 with a float64 mean (memory); agrees with the earlier form to 1e-8 | KL/TV runs of the wide models |
| 18:26 | jobs sharing a GPU capped at 48% of its memory; text-generation batch limited to 12 GB of cache; long-context jobs given a whole GPU | scheduling only |
| 18:30 | token read-back: rows with no exact match are decoded by the nearest table row | SmolLM2-360M, TinyLlama (rerun) |
| 19:12 | statistics script skips the code histogram of a batch whose codes are not finite | SmolLM2-1.7B on its own samples |

Failures and reruns: 14 of 175 job attempts failed (out-of-memory from GPU sharing, and one run with
non-finite codes; list in `results/logs/remote/queue.log`); every failed job was rerun to completion. Final state: 159 of 159 jobs finished,
12.1 GPU-hours of jobs in 3.0 hours of queue time on four GPUs (`results/compute/`).
Transfer check: 741 result files compared by SHA-256 between instance and laptop, no mismatch
(`results/compute/remote_sha256.txt`).
