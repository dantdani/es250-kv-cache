#!/bin/bash
# One-time setup on the 4 x H100 instance (11 December 2026). From the project root:  bash cloud/setup_h100.sh
# Creates .venv_gpu (system CUDA PyTorch + Hugging Face stack), writes the text corpora, downloads the
# twelve Hugging Face models (all ungated; no token is read or written).
set -uo pipefail
cd "$(dirname "$0")/.."
mkdir -p data/corpora results/logs
python3 -m venv --system-site-packages .venv_gpu
PY=.venv_gpu/bin/python
$PY -m pip install -q --upgrade pip
$PY -m pip install -q "transformers==5.24.1" datasets accelerate safetensors scipy pyarrow huggingface_hub \
    || $PY -m pip install -q transformers datasets accelerate safetensors scipy pyarrow huggingface_hub
$PY -c 'import torch, transformers, datasets, numpy, scipy; print("torch", torch.__version__, "| cuda", torch.version.cuda, "| gpus", torch.cuda.device_count(), "| transformers", transformers.__version__, "| datasets", datasets.__version__, "| numpy", numpy.__version__, "| scipy", scipy.__version__)'
( $PY code/prepare_corpora.py --out data/corpora > results/logs/corpora.log 2>&1; echo corpora-finished >> results/logs/corpora.log ) &
$PY - <<'EOF'
import time
from concurrent.futures import ThreadPoolExecutor
from huggingface_hub import snapshot_download
M = ["Qwen/Qwen2.5-0.5B", "HuggingFaceTB/SmolLM2-135M", "HuggingFaceTB/SmolLM2-360M", "openai-community/gpt2",
     "Qwen/Qwen2.5-7B", "openai-community/gpt2-medium", "openai-community/gpt2-large", "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
     "Qwen/Qwen2.5-1.5B", "HuggingFaceTB/SmolLM2-1.7B", "openai-community/gpt2-xl", "mistralai/Mistral-7B-v0.1"]
def get(m):
    t = time.time()
    try:
        snapshot_download(m, allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model"], max_workers=8)
        return f"ok    {m}  {time.time() - t:.0f}s"
    except Exception as e:
        return f"FAIL  {m}  {type(e).__name__}: {str(e)[:200]}"
with ThreadPoolExecutor(4) as ex:
    for r in ex.map(get, M):
        print(r, flush=True)
EOF
wait
cat results/logs/corpora.log
du -sh ~/.cache/huggingface/hub | tail -1
df -h . | tail -1
echo setup-finished
