#!/bin/bash
# FPGA golden-model experiments: isolation of the cache and the cache-precision sweep.
set -e
cd "$(dirname "$0")"
PY=../../.venv/bin/python; CK=../../third_party/stories260K/stories260K.bin
$PY golden_eval.py $CK ../../data/natlong_eval.npy natlong 512 --jobs 3
$PY golden_eval.py $CK ../../data/model_eval.npy   model   384 --jobs 3
$PY golden_eval.py $CK greedy                   greedy  384 --jobs 3
