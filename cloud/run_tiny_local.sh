#!/bin/bash
# stories260K runs on a CPU (the model has 260K parameters). Run from the repository root.
# Needs (not in the repository, see README.md):
#   data/tinyllamas/stories260K/stories260K.bin and tok512.bin   llama2.c checkpoint and tokenizer
#   data/tinystories/valid_tok512_stream.npy, valid_tok512_starts.npy   from code/companion/prepare_tinystories.py
#   data/corpora/*.jsonl                                              from code/prepare_corpora.py
set -e
cd "$(dirname "$0")/../code"
PY=${PYTHON:-python}
T="--model tiny --ckpt ../data/tinyllamas/stories260K/stories260K.bin --tok ../data/tinyllamas/stories260K/tok512.bin --stream ../data/tinystories/valid_tok512_stream.npy --starts ../data/tinystories/valid_tok512_starts.npy --threads 4 --corpora ../data/corpora"
$PY stream_stats.py $T --dataset tinystories_stream --n_seqs 4096 --seq_len 512 --out ../results/stream/stories260k/tinystories_stream
$PY stream_stats.py $T --dataset tinystories_stream --n_seqs 400 --seq_len 512 --out ../results/stream/stories260k/tinystories_orig400
$PY stream_stats.py $T --dataset generated --n_seqs 1024 --seq_len 512 --out ../results/stream/stories260k/generated
for ds in wikitext2 c4 fineweb_edu pg19; do
  $PY stream_stats.py $T --dataset $ds --n_seqs 1024 --seq_len 512 --out ../results/stream/stories260k/$ds
done
