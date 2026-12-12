# FPGA case study: llama2.c stories260K on an Opal Kelly XEM7310

Accelerator repository commit `642fc49`, Artix-7 xc7a75t. Model: 5 layers, width 64, 8 heads,
4 key-value heads of width 8, vocabulary 512, 260,032 parameters. Every number, with source
file and line or key: `results/fpga/fpga_numbers.json` (also `fpga_table.csv`, `numbers.tex`).

Evidence: **[R]** synthesis/implementation report; **[G]** software simulation (golden model:
the bit-exact C++ model of the accelerator); **[F]** software simulation (fp32 PyTorch model,
one component quantized, not bit-exact); **[A]** stated in the original accelerator README
(`fpga/ORIGINAL_README.md`), not re-measured for the paper; **[E]** analytical estimate; **[S]** accelerator source code, exact.
**No hardware measurement**: no board was attached.

## 1. Stored formats

| Object | Format and metadata | Stored bits | vs fp32 | Physical storage |
|---|---|---|---|---|
| Weights | FP4 E2M1 (sign, 3-bit code for 0, 0.5, 1, 1.5, 2, 3, 4, 6); 8-bit scale per 16 weights (4-bit mantissa, 4-bit exponent); one fp32 scale per tensor; RMSNorm gains folded in | 4.5 per weight [S] | 7.11x | 1,253,376-bit ROM in block RAM [S]; 4.82 bits per checkpoint parameter with the zero padding [E] |
| KV cache | int8, keys after RoPE; one int8 power-of-two exponent per 8 numbers, per layer and position | 9 per number [S] | 3.56x (4x nominal) | 288-bit rows; 737,280 bits for 256 positions [S]; 24 of the 82 block-RAM tiles [E] |
| Activations | int8, one power-of-two exponent per vector | not stored | | registers |

## 2. Predictive cost by quantized component

Against fp32 llama2.c; teacher forcing; 384 natural-text sequences x 255 positions; 95%
intervals over sequences.

| Quantized | KL, bits/token | TV | Top-1 agreement | Evidence |
|---|---|---|---|---|
| Cache only (int8, kept quantized as on the chip) | 0.0064 [0.0062, 0.0066] | 0.025 | 96.7% | [F] |
| Weights only (FP4) | 0.247 [0.243, 0.250] | 0.181 | 77.7% | [F], run of 11 Dec |
| Activations only (int8, queries included) | 0.0041 [0.0041, 0.0042] | 0.022 | 97.0% | [F], run of 11 Dec |
| Weights, activations, lookup tables (16-bit cache) | 0.252 [0.248, 0.256] | 0.183 | 77.4% | [G] |
| Combined, as built | 0.264 [0.261, 0.268] | 0.187 | 77.0% [76.7, 77.3] | [G] |

- The weights carry the loss: the weight-only KL is 93% of the combined KL. Activations and
  cache each cost under 0.007 bit; the three single-component KLs sum to 0.257. The int8 cache
  adds 0.012 bit (4.6%) to the rest of the arithmetic [E].
- The golden model cannot quantize weights or activations separately; the two rows of 11 Dec
  are an fp32 emulation (`results/fpga/decomp_eval.py`; the accelerator's weight converter, exact
  softmax and SiLU). With both switched on it gives 0.252 bit and differs from the golden model
  by 0.0076 bit, against 0.0067 bit between two numerically equivalent golden-model runs.
  Model samples give 0.0067 / 0.237 / 0.0041 / 0.243 / 0.253 in table order.

## 3. Reconstruction, memory traffic, resources, timing

| Quantity | Value | Evidence |
|---|---|---|
| Cache dequantization | no multiplier; 8 barrel shifts per row read (one exponent difference per head) | [S] |
| Weight decoding | shift-add select per weight; one 4-bit multiply and one shift per 16 weights | [S] |
| Cache traffic per token | read 46.3 kB (mean over 256 positions; 92.2 kB at the last), written 360 bytes; an fp32 cache would read 164.5 kB | [E] |
| Weight ROM read per token | 156.7 kB | [E] |
| Cache share of memory traffic | 23% mean, 37% at position 255 | [E] |
| Attention scan | 1,285 of 10,000 cycles per token | [E]; cycle count [A] |
| Throughput | 13,333 tokens/s (133.33 MHz / 10,000 cycles); 9,053 over USB | [A] |
| Logic | xc7a75tfgg484-1, routed: 40,058 of 47,200 LUTs; 41,915 flip-flops; 152 of 180 DSPs | [R] |
| Block RAM | 82 of 105 tiles (74 RAMB36 + 16 RAMB18) | [R] |
| Timing | 7.5 ns kernel clock; worst setup slack 0.046 ns, hold 0.024 ns; constraints met | [R] |

A cache row is read in one clock whatever its width: fewer cache bits buy context length, not
speed. An fp32 cache of 256 positions needs 87 tiles (145 with the rest of the design, 105
available), fp16 45 (103); int8 in all free block RAM holds 601 positions [E].

## 4. Cache formats at equal KL

Stored bits per number, metadata included, needed for a given KL; fp32 model, cache compressed
once, natural text [F]. Log-linear interpolation between measured widths; smallest measured
width in parentheses.

| Format family | KL <= 0.1 bit | KL <= 0.01 bit |
|---|---|---|
| Integers, power-of-two scale per 8 numbers (the accelerator's) | 6.9 (7) | 8.4 (9) |
| Integers, offset and scale per 32 numbers (KIVI-style) | 6.4 (7) | above 7, not measured |
| Lloyd-Max codebook per channel, no per-token metadata | 4.4 (5) | above 6, not measured |

The built format (9 bits) gives KL 0.0039; FP4 E2M1 at 5 bits gives 0.81 to 1.17. The
per-channel codebook reaches 0.1 bit with 2.5 fewer stored bits than the accelerator's family;
it reconstructs by table lookup and its codebook storage is not counted. A second, independent
run of the same sweep gives 7.0 / 8.4 and 6.4 / 7.9 for the first two families. The data of this
section come from the earlier exploratory runs and are not in this repository; the paper does not
use them.

## 5. Reproduced, not reproduced, open

- Reproduced in software (re-run 11 Dec): the golden model regenerates the 8 committed golden
  token files (2,022 positions); `convert.py` regenerates the weight ROM byte for byte.
- Not reproduced: the 85.3% top-1 agreement stated in the original README [A]; its reference outputs are not in the
  repository. The same teacher-forced comparison gives 1,388 / 1,763 = 78.7% on the repository's
  8 prompts, 81.4% [80.9, 81.9] on 256 greedy continuations, 79.0% on model samples and 77.0%
  on natural text [G].
- Not measured: tokens per second, cycles per token, and that the board reproduces the golden
  tokens [A]. The chip returns the argmax only; its logits cannot be read.
- Inferred: the block-RAM split between cache (24 tiles) and the rest (58), since no
  hierarchical utilization report exists; memory traffic, counted from the loop structure and
  its `II = 1` pragmas without a simulation trace. Placement of 81,088 bits of side tables is
  unknown.
- Not synthesized: any cache width other than int8. LUT, DSP and timing cost are unknown; the
  built design closes timing with 0.046 ns of slack.
- Not bit-exact: the weight-only and activation-only rows (section 2).
- Section 4 holds for fp32 weights and a cache compressed once. Inside the accelerator's
  arithmetic, cache-precision comparisons sit on the 0.0067-bit rounding floor [G].
