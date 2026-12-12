#!/bin/bash
# Copy finished results from the instance (safe while runs are going; rerun any time).
#   bash cloud/fetch.sh ubuntu@<ip> [full]      "full" also copies the per-snapshot moment files and example samples
set -uo pipefail
HOST=${1:?usage: fetch.sh ubuntu@<ip> [full]}
cd "$(dirname "$0")/.."
EX=(--exclude 'sample_*.npy' --exclude 'chunks/' --exclude '*.tmp*')
[ "${2:-}" = full ] || EX+=(--exclude 'snap_*.npz' --exclude 'examples.npz' --exclude 'rows.npz')
mkdir -p results/stream results/pred results/queue_remote results/logs/remote
rsync -az -e "ssh -o BatchMode=yes" "${EX[@]}" "$HOST:es250_kv/results/stream/" results/stream/
rsync -az -e "ssh -o BatchMode=yes" "${EX[@]}" "$HOST:es250_kv/results/pred/" results/pred/ 2>/dev/null
rsync -az --delete -e "ssh -o BatchMode=yes" --exclude 'jobs/' "$HOST:es250_kv/results/queue/" results/queue_remote/
mkdir -p results/injectivity results/coders_gpu
rsync -az -e "ssh -o BatchMode=yes" "$HOST:es250_kv/results/injectivity/" results/injectivity/ 2>/dev/null
rsync -az -e "ssh -o BatchMode=yes" "$HOST:es250_kv/results/coders_gpu/" results/coders_gpu/ 2>/dev/null
rsync -az -e "ssh -o BatchMode=yes" "$HOST:es250_kv/results/logs/queue.log" results/logs/remote/ 2>/dev/null
ls results/stream/*/*/done.json 2>/dev/null | wc -l
