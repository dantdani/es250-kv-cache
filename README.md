# How Much Information Must a KV Cache Retain?

Code, results and FPGA sources for my final paper in ES 250 (Information Theory, Harvard, Fall 2026).

A transformer stores keys and values for every past token, and that cache is often compressed. The paper asks two questions: how many bits it takes to reconstruct the cache, and how much of what compression throws away actually matters for predicting the next token. I measured both on thirteen language models, from stories260K to Mistral-7B, and used an FPGA accelerator I built as a hardware case study.

## Repository layout

| Path | Contents |
| --- | --- |
| `code/` | Experiments and analysis |
| `cloud/` | Setup and job queue for the GPU runs |
| `results/` | Measured results (CSV, JSON, NPZ) |
| `paper/` | Figures, tables and numbers used in the paper, and the scripts that make them |
| `docs/` | [Methods](docs/METHODS.md), [findings](docs/FINDINGS.md), [estimator validation](docs/ESTIMATOR_AUDIT.md), [FPGA case study](docs/FPGA_CASE_STUDY.md) |
| `fpga/` | The accelerator (HLS kernel, SystemVerilog, host program) and its software analysis. See [fpga/README.md](fpga/README.md) |

Main scripts in `code/`:

| Script | Measures |
| --- | --- |
| `stream_stats.py` | Cache statistics, entropy deficit and distortion of each cache format |
| `pred_stream.py` | Change in next-token predictions (KL divergence, total variation) |
| `coders.py` | Coders that exploit correlation between tokens |
| `injectivity_ext.py` | Whether the input tokens can be recovered from the cache |
| `estimator_validation.py` | The entropy estimator, on sources with known answers |

## Setup

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
```

## Reproduce the figures and tables

This uses the committed results and takes a few minutes on a CPU.

```bash
cd code
python make_stream_figs.py --analysis ../results/analysis --out ../results/figures_stream
python make_pred_figs.py --analysis ../results/analysis_pred --out ../results/figures_pred --main fineweb_2k
python make_findings.py
cd ../results/estimator_validation && python analyze.py
cd ../../paper/tools
python make_paper_tables.py
python paper_figs.py --install
```

`make_paper_tables.py` also cross-checks the tables against the documents. It reports five known mismatches and exits with status 1; none is an error in a table.

## Rerun the experiments

```bash
# Entropy estimator (CPU)
cd code && python estimator_validation.py --out ../results/estimator_validation --workers 8

# stories260K (CPU); needs the checkpoint from huggingface.co/karpathy/tinyllamas
python prepare_corpora.py --out ../data/corpora
bash ../cloud/run_tiny_local.sh

# The twelve larger models (CUDA GPUs)
cd .. && bash cloud/setup_h100.sh
mkdir -p results/queue && python cloud/make_jobs.py > results/queue/jobs.jsonl
python cloud/gpu_queue.py --jobs results/queue/jobs.jsonl --gpus 0 1 2 3

# Turn the raw runs into tables
cd code
python analyze_stream.py --runs ../results/stream --out ../results/analysis
python analyze_pred.py --runs ../results/pred --out ../results/analysis_pred
```

The full sweep took 12.1 GPU-hours on four NVIDIA H100s and wrote 17 GB of raw output, which is not in the repository.

## Limitations

- The hardware numbers in the paper come from synthesis reports and a bit-exact software model, not from new measurements on the board.
- Only the cache formats and models listed in [docs/METHODS.md](docs/METHODS.md) were tested.
