# How Much Information Must a KV Cache Retain?

Code, numerical results and FPGA sources for the ES 250 (Information Theory, Harvard, Fall 2026)
final paper by Dandi Desta. The paper asks how many bits are needed to reconstruct a transformer's
key-value (KV) cache and how much of what compression discards matters for predicting the next
token; it measures both on thirteen language models and uses an FPGA accelerator as a hardware
case study.

## Directory structure

| path | contents |
|---|---|
| `code/` | experiments and analysis: `stream_stats.py` (cache statistics, entropy deficit, per-channel distortion of every cache format), `pred_stream.py` (KL divergence and total variation), `injectivity_ext.py` (token recoverability), `coders.py` (coders with memory, synthetic AR(1) control), `estimator_validation.py` (entropy estimator on sources with known answers), `prepare_corpora.py`, `text_sources.py`, `analyze_stream.py`, `analyze_pred.py`, `make_stream_figs.py`, `make_pred_figs.py`, `make_findings.py` |
| `code/companion/` | shared modules: `quantizers.py` (all cache formats), `tinyllama.py` (llama2.c in PyTorch), `injectivity_test.py`, `injectivity_gpt2.py`, `prepare_tinystories.py` |
| `code/quant.py`, `code/tinyllama.py`, `code/prep_data.py`, `code/mk_long.py` | tiny-model code used only by the hardware case study (`fpga/analysis/`) |
| `cloud/` | multi-GPU job queue and setup used for the twelve larger models |
| `results/` | numerical results as CSV and JSON (see below) |
| `paper/` | the figures, tables and numerical macros used in the paper and its appendix, and the scripts that write them (`paper/tools/`) |
| `fpga/` | the accelerator's original sources, constraints, ROM image and implementation reports, unmodified, and the software analysis of the case study; see `fpga/README.md` |
| `docs/` | methodology (`METHODS_DEC11.md`), all findings with their numbers (`FINDINGS_DEC11.md`, generated), estimator audit, FPGA case study |
| `tools/` | `reduce_per_channel.py` (how the committed per-channel arrays were derived), `extra_numbers.py` |

`results/`: `analysis/` and `analysis_pred/` are the tables behind every figure; `stream/` and
`pred/` hold one manifest per run (arguments, seeds, package versions, hash of the script, the
documents of every sequence); `estimator_validation/`, `injectivity/`, `coders*/`, `fpga*/` are
the outputs of the corresponding experiments; `queue_remote/`, `compute/` and `logs/` are the job
list, timings and failure log of the GPU sweep.

## Experimental setup

- Models: stories260K (llama2.c, CPU) and GPT-2 / medium / large / XL, SmolLM2-135M / 360M / 1.7B,
  TinyLlama-1.1B, Qwen2.5-0.5B / 1.5B / 7B, Mistral-7B (Hugging Face, ungated), 32-bit inference.
- Text: C4, FineWeb-Edu, WikiText-2, PG-19 (up to 4,096 sequences of 512 tokens), model-generated
  text, two synthetic token sources, TinyStories for stories260K.
- Hardware: the twelve larger models ran on one instance with four NVIDIA H100 (80 GB): 159 jobs,
  12.1 GPU-hours (`results/compute/summary.json`). Everything else ran on a laptop CPU.
- Details and the definition of every quantity: `docs/METHODS_DEC11.md`.

## Setup

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
```

Not in the repository (downloaded or regenerated): the text corpora (`code/prepare_corpora.py`
downloads them from the Hugging Face Hub into `data/corpora/`), the Hugging Face models, the
stories260K checkpoint `stories260K.bin` (https://huggingface.co/karpathy/tinyllamas, folder
`stories260K`; the tokenizer is committed as `fpga/xem7310/fp4/tok512.bin`), TinyStories
validation text, and the raw run outputs (17 GB).

## Reproduce the figures, tables and numbers from the committed results (CPU, a few minutes)

```bash
cd code
python make_stream_figs.py --analysis ../results/analysis --out ../results/figures_stream
python make_pred_figs.py --analysis ../results/analysis_pred --out ../results/figures_pred --main fineweb_2k
python make_findings.py                                   # rewrites docs/FINDINGS_DEC11.md
cd ../results/estimator_validation && python analyze.py   # estimator tables and macros
cd ../../paper/tools
python make_paper_tables.py                               # paper/tables/tab_*.tex
python paper_figs.py --install                            # paper/figures/*.pdf
cd ../.. && python tools/extra_numbers.py
```

`make_paper_tables.py` ends with exit status 1 because five of its 659 cross-checks disagree. All
five are understood and none is an error in a table: three macros of `paper/numbers/stream.tex`
describe stories260K on C4 while the table row is on TinyStories; one sentence of the findings
document quotes a different estimator; one interval end is rounded differently in a document.

## Rerun the experiments

```bash
# entropy estimator on known sources (CPU; 257 configurations)
cd code && python estimator_validation.py --out ../results/estimator_validation --workers 8

# synthetic AR(1) control of the coders (CPU, a few minutes)
python coders.py --synthetic --rhos 0 0.5 0.9 0.95 0.99 --threads 3 --out ../results/coders/synthetic.json

# stories260K (CPU); needs the checkpoint, the corpora and the tokenized TinyStories stream
python prepare_corpora.py --out ../data/corpora
bash ../cloud/run_tiny_local.sh

# twelve larger models on CUDA GPUs: setup, job list, queue (two jobs per GPU; large models take a whole GPU)
cd .. && bash cloud/setup_h100.sh
mkdir -p results/queue && python cloud/make_jobs.py > results/queue/jobs.jsonl
python cloud/gpu_queue.py --jobs results/queue/jobs.jsonl --gpus 0 1 2 3

# tables from the raw runs
cd code
python analyze_stream.py --runs ../results/stream --out ../results/analysis
python analyze_pred.py --runs ../results/pred --out ../results/analysis_pred
```

Every job is one command line, so a single GPU is enough to run any of them alone; the exact
commands of the reported sweep are in `results/queue_remote/jobs.jsonl`. The job commands expect
the interpreter `.venv_gpu/bin/python` that `cloud/setup_h100.sh` creates.

## Where each reported result comes from

| in the paper | file used by the paper | written by | from |
|---|---|---|---|
| Fig. 1, entropy deficit per model and text source | `paper/figures/F2_text_sources.pdf` | `paper/tools/paper_figs.py` (calls `code/make_stream_figs.py`) | `results/analysis/source.csv` |
| Fig. 2, key channels below the scalar bound, autocorrelation | `F5_memory.pdf` | same | `results/analysis/bounds.csv` |
| Fig. 3, KL and TV against bits | `P1_bits_longest.pdf` | `paper_figs.py` (calls `code/make_pred_figs.py`) | `results/analysis_pred/oneshot.csv` |
| Appendix figures: autocorrelation, context length, greedy continuations, inference precision | `F6_autocorrelation_wide.pdf`, `P4_context.pdf`, `P7_generation_survival.pdf`, `P8_inference_precision.pdf` | `paper_figs.py` | `results/analysis/per_channel/*.npz`, `oneshot.csv`, `curves.npz`, `precision.csv` |
| Appendix tables | `paper/tables/tab_est.tex`, `tab_cache.tex`, `tab_pred.tex`, `tab_fpga.tex` | `paper/tools/make_paper_tables.py` | `results/estimator_validation/tables/`, `results/analysis/*.csv`, `results/analysis_pred/*.csv`, `results/fpga/fpga_numbers.json` |
| Numbers in the text | `paper/numbers/*.tex` (the comment after each macro names its column and filter), `docs/FINDINGS_DEC11.md` | `make_stream_figs.py`, `make_pred_figs.py`, `results/estimator_validation/analyze.py`, `make_findings.py`, `tools/extra_numbers.py` | the same tables |
| Tables in `results/analysis*` | | `analyze_stream.py`, `analyze_pred.py` | raw outputs of `stream_stats.py`, `pred_stream.py` (manifests in `results/stream`, `results/pred`) |
| Token recoverability | `results/injectivity/*.json` | `injectivity_ext.py`, `companion/injectivity_gpt2.py` | |
| Synthetic AR(1) control | `results/coders/synthetic.json` | `coders.py --synthetic` | |
| Hardware case study | `results/fpga/fpga_numbers.json` (every entry names its source file and line or key) | `fpga/analysis/`, the implementation reports in `fpga/xem7310/bitstreams/` | see `fpga/README.md` |

## Verified for this repository (11 December 2026, CPU)

- The six commands above for stream figures, predictive figures, findings, estimator analysis,
  paper tables and paper figures run from a copy of the committed files. They reproduce
  byte for byte: `paper/numbers/stream.tex`, `pred.tex` and `estimator.tex`, the four tables in
  `paper/tables/`, the twelve intermediate tables, `docs/FINDINGS_DEC11.md`, and the seven figures
  used in the paper.
- `estimator_validation.py` (one configuration) and `coders.py --synthetic` (recorded arguments)
  reproduce the committed results exactly.
- `stream_stats.py` on stories260K (400 TinyStories sequences) followed by `analyze_stream.py`
  reproduces the committed row of `results/analysis/source.csv` exactly.
- FPGA: 30 of the 35 files taken from the original repository are byte-identical to it; the other
  five (build script, two reports, two READMEs) differ only by nine redacted lines that held an
  account name, a host name and a server alias. The command-processor
  testbench passes in Icarus Verilog; the C++ model reproduces the eight golden token files; the
  weight ROM regenerates byte for byte (`fpga/README.md`).

## Not tested, and limitations

- The GPU experiments (cache statistics, KL/TV, recoverability and coders for the twelve larger
  models) were not rerun for this repository. Their code is the code that produced the results;
  five changes were made to the scripts while the sweep ran (`docs/METHODS_DEC11.md`, section 8),
  and the manifest of each cache-statistics run records the hash of the script version it used.
- Nothing was measured on the FPGA board and nothing was re-synthesized. Throughput and the
  on-board token match are statements of the accelerator's original README.
- The per-channel arrays in `results/analysis/per_channel/` are a reduced copy (C4 for every
  model, TinyStories for stories260K, the arrays the paper uses); the full arrays (1.4 GB) and
  the raw run outputs (17 GB) are regenerated by the experiments. `analyze_stream.py`,
  `analyze_pred.py` and `cloud/report.py` therefore cannot be rerun from the repository alone.
- One statement of the appendix has no script here: that the key channels below the scalar bound
  are not the slowest rotary-embedding coordinates. It came from a one-off analysis of the full
  per-channel arrays.
- Eleven entries of `results/fpga/fpga_numbers.json` cite sources from earlier exploratory runs
  (`docs/RESULTS.md`, `results/tiny/`) that are not in the repository; the paper does not use them.
- Recorded command lines of the seven stories260K runs and three path fields of the FPGA result
  files contained absolute paths of the development machine; these were replaced by
  repository-relative paths, and one evidence label in the FPGA result files was reworded
  (`fpga/README.md`, section Data). No other result file was edited.
- The repository has no license file; add one before publishing if reuse is intended. Files from
  third parties keep their notices (Opal Kelly, Xilinx, see `fpga/README.md`); the model is
  Andrej Karpathy's llama2.c stories260K.
