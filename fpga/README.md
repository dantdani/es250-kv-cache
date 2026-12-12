# FPGA accelerator and the software analysis used in the paper

The accelerator was developed by the author (Dandi Desta) before this paper; it runs Andrej
Karpathy's llama2.c stories260K model. The design evaluated in the paper is `xem7310/`: the whole
model (5 layers, width 64, vocabulary 512) on an Opal Kelly XEM7310, Xilinx Artix-7
xc7a75tfgg484-1. What the paper takes from it, with an evidence label on every number, is in
`../docs/FPGA_CASE_STUDY.md` and `../results/fpga/fpga_numbers.json`.

## Directory map

| path | contents | origin |
|---|---|---|
| `xem7310/rtl/` | board top level, USB command processor, its testbench (SystemVerilog) | original, unmodified |
| `xem7310/constraints/` | pin and clock constraints | original, unmodified |
| `xem7310/fp4/` | kernel source for Vitis HLS, which is also the bit-exact C++ model (`llama_fp4.cpp`, `llama_fp4.h`); weight ROM image `model_rom.h`; tokenizer `tok512.bin`; testbench `tb_fp4.cpp`; `run_hls.tcl`; register map `xllama_fp4_hw.h`; `golden/` (8 prompts and the tokens the model must produce) | original, unmodified |
| `xem7310/build.tcl` | Vivado bitstream build | original, two lines redacted |
| `xem7310/host/fp4_ok_host.py` | host program (FrontPanel USB) | original, unmodified |
| `xem7310/bitstreams/*.rpt` | post-route timing and utilization reports of the built design | original, two header lines redacted in each |
| `xem7310/README.md`, `ORIGINAL_README.md` | the accelerator's own READMEs (`ORIGINAL_README.md` was `README.md` at the top of the original repository) | original, three lines redacted |
| `llama/fp4/convert.py` | checkpoint to weight-ROM converter (the READMEs refer to it at this path) | original, unmodified |
| `SHA256SUMS` | SHA-256 of the 35 files above, and the original hashes of the five redacted files | written for this repository |
| `analysis/` | instrumented copy of the C++ model and the scripts of the paper's hardware case study | written for the paper |
| `README.md` | this file | written for this repository |

The files come from the accelerator repository at commit
`642fc49d38acdd6f85c4d0eb973c7dc8ba423775`. Thirty of the 35 are byte-for-byte copies; five were
redacted (next section). Check: `cd fpga && sha256sum -c SHA256SUMS`.
Copyright notices inside files are kept as they were (Opal Kelly in the constraints file; Xilinx
in `xllama_fp4_hw.h` and in the report headers).

The original READMEs are kept as written apart from the redactions. They name the development
environment (a course server, a macOS SDK location) and files that are not here: the bitstream
`bitstreams/llama_xem7310_top.bit`, and the earlier Spartan-7 design under `llama/` (only its
`fp4/convert.py` and `ref/ref_dump.c` are included). `build.tcl` defaults the FrontPanel
HDL directory to a path under the home directory of the build account; pass your own
directory as its third argument.

## Redactions

Five of the 35 files differ from the original repository, by nine lines in total. An account name,
the host name of the build machine and the alias of the build server were removed at the author's
request before publication. No RTL, HLS source, constraint, ROM image, testbench or golden file
was changed, and no number in the reports was changed.

| file | what was replaced | SHA-256 of the original file |
|---|---|---|
| `xem7310/build.tcl` | line 4 (comment): the server alias; line 8: the default FrontPanel HDL directory, an absolute home-directory path, is now the same path written as `$::env(HOME)/...` | `a0303c5d5b1a3aedfbee1942b494190725a3e60a7b6b8552a02b30cae138ecf4` |
| `xem7310/bitstreams/llama_xem7310_top.utilization.rpt` | header lines 5 and 6: host name and the home-directory part of the report path | `8b4368fb4e5e0178d1b2abb74b258dcbc42e447dd2fde125f87d39b5de3beb5d` |
| `xem7310/bitstreams/llama_xem7310_top.timing.rpt` | header lines 5 and 6: the same | `f83042c56dd6d11abc6283614d19feaf37542131c3d2b41f7e85a3ce9ea822d4` |
| `xem7310/README.md` | lines 89 and 96: the server alias in a heading and in an `rsync` command | `637cdd1ed208ccd3a4556da4fb1a227f5d24dd1f803c6203449b4576d6b86664` |
| `ORIGINAL_README.md` | line 70: the link anchor that follows that heading | `7c8fd692e401d75f5cfeddb848dc3284cd9497b41c6e9669fe3949b0e5e5a284` |

The changed default in `build.tcl` was checked with `tclsh`: without a third argument it expands
to the same directory under the home directory of the invoking account, and a third argument
still overrides it. The build itself was not rerun.

## Not in the repository

| needed for | what | where to get it |
|---|---|---|
| bitstream build | Vivado 2022.2 (the reports say `Vivado v.2022.2 (lin64) Build 3671981`), part xc7a75tfgg484-1 | Xilinx / AMD |
| kernel RTL | Vitis HLS 2022.2. The kernel's Verilog is generated from `xem7310/fp4/llama_fp4.cpp` by `run_hls.tcl` and is not stored here | Xilinx / AMD |
| top level | Opal Kelly FrontPanel HDL for the XEM7310-A75. `llama_xem7310_top.sv` instantiates `okHost`, `okWireOR`, `okWireIn`, `okWireOut`, `okPipeIn`, `okPipeOut`; `build.tcl` reads `okLibrary.v`, `okCoreHarness.v`, `okWireIn.v`, `okWireOut.v`, `okPipeIn.v`, `okPipeOut.v` | Opal Kelly FrontPanel SDK (vendor files) |
| running on a board | the board, the bitstream (original accelerator repository), the FrontPanel Python binding `ok` | Opal Kelly |
| C++ model in software | `ap_int.h` and the other HLS arbitrary-precision headers | `include/` of https://github.com/Xilinx/HLS_arbitrary_Precision_Types (Apache-2.0; commit `200a9ae` was used), or the `include/` directory of a Vitis HLS installation |
| `convert.py`, analysis scripts | checkpoint `stories260K.bin` (SHA-256 `b0a507e7ad0f626624f17112325e66691f9076d622e1d3274d103d00299f2696`) | https://huggingface.co/karpathy/tinyllamas, folder `stories260K`, as linked from the llama2.c README (the tokenizer is committed as `xem7310/fp4/tok512.bin`) |
| `tb_fp4.cpp` reference inputs, `tok_encode.c` | `run.c` of https://github.com/karpathy/llama2.c; for `tb_fp4.cpp` also `llama/ref/ref_dump.c` (included) | upstream |
| analysis scripts | Python with numpy, PyTorch, scipy; `quant.py` and `tinyllama.py` of the paper's tiny-model code (in `code/` at the repository root); evaluation token arrays `data/natlong_eval.npy`, `data/model_eval.npy` (not committed; made by `code/mk_long.py` and `code/prep_data.py`) | see the top-level README |

## Rebuild

Condensed from `xem7310/README.md`, `fp4/run_hls.tcl` and `build.tcl`. Not run for this
repository (see "Not tested").

```bash
# weight ROM from the checkpoint (model_rom.h is already committed)
python llama/fp4/convert.py <stories260K.bin> xem7310/fp4/model_rom.h
# HLS synthesis, RTL co-simulation of 8 positions against <gold>/s260K.tokens, IP export.
# <ref> = reference directory for tb_fp4.cpp, <gold> = its output directory (see check 3 below)
FP4_STEPS="csynth cosim syn" FP4_REF=<ref> FP4_OUT=<gold> vitis_hls -f xem7310/fp4/run_hls.tcl
# bitstream; FP4_CLK_DIV divides the 1 GHz VCO (7.5 gives 133.33 MHz, the built design).
# The script writes a bitstream only if setup and hold slack are non-negative.
FP4_CLK_DIV=7.5 vivado -mode batch -source xem7310/build.tcl \
    -tclargs fp4_hls/sol1/impl/ip <out_dir> <frontpanel_hdl_dir>
```

## Software checks

Run from the repository root. `AP` = the `include/` directory of the ap_types headers, `CK` = the
checkpoint, `LLAMA2C` = a directory holding llama2.c's `run.c`. Build products go to `build/`.

```bash
# 1. the files match the checksum list (30 unmodified, 5 redacted)
(cd fpga && sha256sum -c SHA256SUMS)

# 2. command-processor testbench (Icarus Verilog); must print TB_CMD_PROC PASS
mkdir -p build
iverilog -g2012 -o build/tb_fp_cmd_proc.vvp fpga/xem7310/rtl/fp_cmd_proc.sv fpga/xem7310/rtl/tb_fp_cmd_proc.sv
vvp build/tb_fp_cmd_proc.vvp

# 3a. bit-exact C++ model against the committed golden tokens, original testbench.
#     tb_fp4 needs fp32 reference dumps made by ref_dump.c of the original repository.
gcc -O3 -DTESTING -I$LLAMA2C -o build/ref_dump fpga/llama/ref/ref_dump.c -lm
mkdir -p build/ref_out/tok build/gold
G=fpga/xem7310/fp4/golden; T=fpga/xem7310/fp4/tok512.bin
./build/ref_dump $CK $T "$(cat $G/s260K.prompt.txt)" 256 build/ref_out/s260K
for i in 1 2 3 4 5 6 7; do ./build/ref_dump $CK $T "$(cat $G/c260_$i.prompt.txt)" 256 build/ref_out/tok/c260_$i; done
g++ -O2 -ffp-contract=off -I$AP -Ifpga/xem7310/fp4 -o build/tb_fast fpga/xem7310/fp4/tb_fp4.cpp fpga/xem7310/fp4/llama_fp4.cpp
./build/tb_fast build/ref_out build/gold 256
for f in $G/*.tokens; do cmp $f build/gold/$(basename $f); done

# 3b. the same check with the instrumented copy; needs only the committed files and the headers.
#     Must print: selftest ok; golden check PASS (2022 positions, kb=8 vb=8)
g++ -O3 -march=native -ffp-contract=off -I$AP -Ifpga/analysis -Ifpga/xem7310/fp4 \
    -o build/fp4_eval fpga/analysis/fp4_eval.cpp fpga/analysis/llama_fp4_inst.cpp
./build/fp4_eval golden fpga/xem7310/fp4/golden

# 4. the weight ROM is regenerated byte for byte
python fpga/llama/fp4/convert.py $CK build/model_rom.h && cmp build/model_rom.h fpga/xem7310/fp4/model_rom.h

# 5. the hardware-accounting script regenerates its saved output
python fpga/analysis/fpga_hw.py build/hardware.json && cmp build/hardware.json results/fpga_hw/hardware.json
```

`-ffp-contract=off` is required: the model's floating-point steps are single IEEE operations and
must not be fused. The `ref_dump` command lines in 3a were reconstructed for this repository;
their `.prompt` and `.argmax` outputs were identical to the reference dumps used for the paper.

## Analysis code (`analysis/`)

| file | purpose |
|---|---|
| `llama_fp4_inst.cpp`, `fp4_inst.h`, `fp4_eval.cpp` | instrumented software copy of the C++ model and its driver (`golden` and `tf` modes; see the header of `fp4_eval.cpp`) |
| `llama_fp4.h` | byte-identical to `../xem7310/fp4/llama_fp4.h` |
| `golden_eval.py` | cache isolated from the rest of the numerics, and the cache-precision sweep inside the instrumented model -> `results/fpga_golden/summary_<tag>.json`, `metrics_<tag>.npz`, `tokens_<tag>.npy` |
| `golden_cache_stats.py` | statistics of the cache contents the model writes -> `results/fpga_golden/cache_dump_stats.{json,npz}` |
| `decomp_eval.py` | weight-only and activation-only rows (fp32 PyTorch emulation, not bit-exact) -> `decomp_<tag>.json` |
| `fpga_hw.py` | block RAM, context capacity and cache traffic against cache precision -> `results/fpga_hw/hardware.json` |
| `run_golden.sh` | launch script for `golden_eval.py` |
| `tok_encode.c` | tokenizes TinyStories text with llama2.c's own `encode()` (data preparation) |

`model_rom.h` is not duplicated: in the paper's working folder it was a link to the original
file, and the build takes it from `../xem7310/fp4/model_rom.h` through the include path
(`-Ifpga/xem7310/fp4`, check 3b). No source line was changed for this.

The scripts keep the layout of the paper's working folder, now relative to the repository root:
`build/fp4_eval` and `build/golden_tmp/`, `third_party/stories260K/stories260K.bin`,
`data/*.npy`, `code/quant.py` and `code/tinyllama.py`, `results/fpga_golden/`, and `.venv/` for
`run_golden.sh`. Header comments inside the scripts still use the old names (`code/...`,
`fpga_golden/...`, `results/fpga/decomp_eval.py`). `golden_eval.py` imports `quant` and
`tinyllama` as plain modules, so run it with `PYTHONPATH=../../code` from `fpga/analysis/`.

The committed summaries were made with 384 (natlong), 256 (model) and 256 (greedy) sequences:

```bash
cd fpga/analysis
PYTHONPATH=../../code python golden_eval.py $CK ../../data/natlong_eval.npy natlong 384 --jobs 4
PYTHONPATH=../../code python golden_eval.py $CK ../../data/model_eval.npy   model   256 --jobs 3
PYTHONPATH=../../code python golden_eval.py $CK greedy                      greedy  256 --jobs 3
PYTHONPATH=../../code python golden_cache_stats.py natlong 384
python decomp_eval.py natlong --threads 2
python decomp_eval.py model --threads 2
```

`run_golden.sh` asks for 512 / 384 / 384 sequences instead; those counts are as they were in the
paper's folder and do not correspond to the committed summaries. `decomp_eval.py` writes
`decomp_<tag>.json` beside itself; the committed outputs are in `results/fpga/`.

### Changes relative to the versions used for the paper

Path strings only; nothing else was edited.

| file | was | is |
|---|---|---|
| `golden_eval.py` | `--src` default `../data/natlong_eval.npy` | `../../data/natlong_eval.npy` |
| `golden_eval.py` | `{HERE}/../results/fpga_golden`, `{HERE}/../build/golden_tmp`, `{HERE}/../build/fp4_eval` | the same with `{HERE}/../../` |
| `golden_cache_stats.py` | `{HERE}/../build/golden_tmp`, `{HERE}/../results/fpga_golden` | the same with `{HERE}/../../` |
| `run_golden.sh` | `../.venv/bin/python`, `../third_party/stories260K/stories260K.bin`, `../data/natlong_eval.npy`, `../data/model_eval.npy` | the same with `../../` |
| `decomp_eval.py` | `--convert` default `{ROOT}/../neural-reflex-fpga/llama/fp4/convert.py` | `{ROOT}/fpga/llama/fp4/convert.py` |

The scripts moved one directory deeper (from `code/` to `fpga/analysis/`), and `decomp_eval.py`
moved from `results/fpga/` to `fpga/analysis/`, where its `ROOT` (two levels up) is again the
repository root. `fp4_eval.cpp`, `fp4_inst.h`, `llama_fp4.h`, `llama_fp4_inst.cpp`, `fpga_hw.py`
and `tok_encode.c` are byte-identical to the versions used for the paper.

### How `llama_fp4_inst.cpp` differs from `llama_fp4.cpp`

`diff xem7310/fp4/llama_fp4.cpp analysis/llama_fp4_inst.cpp`: 52 hunks, 119 lines removed (44 of
them `#pragma HLS` lines or loop labels), 138 added; all other lines are identical.

Added:
- a header comment, `#include "fp4_inst.h"`, and the instrumentation state: cache payload widths
  `g_kb`, `g_vb` (run-time, default 8), the classifier's integer dot products, its input
  exponent, the final RMSNorm scalar computed in double precision, an optional record of every
  cache write, and `fp4_cls_bh()`;
- `pow2exp_q` and `roundq_q`, versions of the quantizer's exponent and rounding functions for a
  code range `[-qmax, qmax]`, and `fp4_selftest()`, which compares them with the original
  functions at `qmax = 127` on 2,000,000 pseudo-random inputs;
- `i2f_any`, which calls the original `i2f48` inside +-2^46 and uses a plain cast outside.

Rewritten, so not textually the original arithmetic:
- cache storage: the 36-byte rows (32 int8 codes and 4 int8 exponents; layers 0-3 in one array,
  layer 4 in another) became `int32` code arrays and `int` exponent arrays per layer and position;
- the matmul inner product: `ap_int` arithmetic through the ROM accessor `romL` and `wmul3`
  became a native `int` / `int64_t` loop over the same ROM arrays;
- `rope_store`: the key and value groups use the general quantizer with the selected width; the
  query groups still call the original functions;
- `attention`: scores, products, sums and accumulators changed from `ap_int` / `ap_uint` types of
  16 to 45 bits to 32- and 64-bit native integers, and two shift clamps raised (24 to 62, 44 to
  62).

The diff therefore does not by itself show that the arithmetic is unchanged. That the
instrumented copy equals the original at 8-bit cache width rests on tests: the self-test above,
and both models reproducing the eight committed golden token files (checks 3a and 3b). Those
files hold the argmax token of eight greedy generations; equality of every intermediate value on
other inputs is not established by them.

## Data

| path | contents |
|---|---|
| `../results/fpga/fpga_numbers.json`, `fpga_table.csv`, `numbers.tex` | the index of the paper's FPGA numbers in three formats: 120 entries, each with value, unit, evidence label and a source (file with line number, or JSON file with key) |
| `../results/fpga/decomp_{natlong,model}.{json,log}` | outputs of `decomp_eval.py` (11 December 2026) |
| `../results/fpga_golden/summary_{natlong,model,greedy,smoke}.json` | outputs of `golden_eval.py` (means and 95% intervals) |
| `../results/fpga_golden/tokens_{natlong,model,greedy,smoke}.npy` | the token histories used (int16; 384, 256, 256 and 8 sequences of 256 positions) |
| `../results/fpga_golden/cache_dump_stats.json` | output of `golden_cache_stats.py natlong 384` |
| `../results/fpga_hw/hardware.json` | output of `fpga_hw.py` |

No script that generates `fpga_numbers.json`, `fpga_table.csv` and `numbers.tex` exists. The
three files are a hand-assembled index; every one of the 120 entries names its source. In the
source fields, `ACCEL/` and `CLONE/` both mean the accelerator repository at commit `642fc49`,
which is `fpga/` here (`ACCEL/README.md` is `fpga/ORIGINAL_README.md`); `fpga_golden/` is
`fpga/analysis/`. The data files are copied with two
edits: absolute paths of the machine on which the paper was prepared were replaced by
repository-relative ones (the `paths` block of `fpga_numbers.json`, `meta.convert_py` in
`decomp_*.json`), and the evidence label "reported by the accelerator's authors, not reproduced"
was reworded to "stated in the original accelerator README, not reproduced".

Not included: `results/fpga_golden/metrics_{natlong,model,greedy,smoke}.npz` (per-position
metrics; 93.5, 61.1, 47.6 and 1.5 MB) and `cache_dump_stats.npz` (10 kB). `golden_eval.py`
rewrites `metrics_<tag>.npz` together with the summary; `golden_cache_stats.py` rewrites
`cache_dump_stats.npz`.

## Verification performed for this repository

11 December 2026, Linux x86-64, Icarus Verilog 12.0, g++ 13.3.0, Python 3.12.3 with numpy 2.5.5.
All builds and outputs were in a scratch directory outside the repository; the commands are
those of "Software checks", with absolute paths.

| check | result |
|---|---|
| 1. hashes | before the redactions, all 35 files were compared with the source clone (commit `642fc49`) by SHA-256 and `cmp`: 0 mismatches. After the redactions, 30 files are identical to the source and 5 differ by exactly the nine lines listed under Redactions (`diff` against the source); `sha256sum -c SHA256SUMS` reports 35 OK |
| 2. `tb_fp_cmd_proc.sv` + `fp_cmd_proc.sv`, `iverilog -g2012`, `vvp` | compiled without messages; printed `cycles=306` and `TB_CMD_PROC PASS`. This testbench drives the command processor against a model of the kernel's control port; the kernel RTL and the board top level were not simulated |
| 3a. `tb_fp4.cpp` + `llama_fp4.cpp` | all 8 generated `.tokens` files identical (`cmp`) to `xem7310/fp4/golden/`: 2,022 positions (7 x 256 + 230). Two of the eight files, `s260K` and `c260_1`, have the same prompt and are identical to each other. The testbench also printed `TOTAL agreement 1388/1763 (78.7%)` with fp32 llama2.c (teacher-forced top-1); the original README states 85.3% |
| 3b. `fp4_eval golden` (instrumented copy) | `selftest ok; golden check PASS (2022 positions, kb=8 vb=8)` |
| 4. `convert.py` on `stories260K.bin` | output byte-identical to `xem7310/fp4/model_rom.h` (SHA-256 `6f030689...2a73`) |
| 5. `fpga_hw.py` | output byte-identical to `results/fpga_hw/hardware.json` |
| path edits, `golden_eval.py` | smoke run (8 sequences) in a scratch mirror of this layout: `tokens_smoke.npy` identical; the 46 systems of the committed `summary_smoke.json` agree within 4.8e-7 (144 of 184 mean/interval triples exactly); the rerun has 18 further systems |
| path edits, `decomp_eval.py natlong` | same mirror: all 40 mean/interval triples and all recorded checks exactly equal to the committed `decomp_natlong.json` |

Not rerun: the full `golden_eval.py` runs (natlong, model, greedy), `golden_cache_stats.py` and
`decomp_eval.py model`. `tok_encode.c` was compiled against llama2.c's `run.c` but not run.

## Not tested

- Nothing was measured on the board, for the paper or for this repository. No board was attached.
- Nothing was re-synthesized or re-implemented, for the paper or for this repository. Vivado and
  Vitis HLS were not run; the HLS C simulation, the RTL co-simulation and the bitstream build of
  "Rebuild" were not repeated, and the kernel's generated RTL was not simulated.
- The throughput (13,333 tokens/s on the chip; 9,053 tokens/s streamed over USB), the cycle
  counts, and the statement that the board reproduces the golden tokens are statements of the
  original accelerator README (`ORIGINAL_README.md`, `xem7310/README.md`). They were not
  reproduced.
- The paper's hardware numbers come from the committed implementation reports
  (`xem7310/bitstreams/*.rpt`: resources, clock, slack) and from software models (the bit-exact
  C++ model, an fp32 PyTorch emulation, and arithmetic on the source's loop structure and
  block-RAM geometry). No cache width other than the built int8 was synthesized.
