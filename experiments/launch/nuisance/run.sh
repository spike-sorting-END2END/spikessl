#!/bin/bash
# N1 / N2 / R1 runner (scripts/theory/exp_nuisance.py). Builds, then evals on GPUs 6 and 7, then latency alone.
cd "$(dirname "$0")/../.."   # experiments/ (the scripts expect it as working directory)
PY="env -u LD_LIBRARY_PATH OPENBLAS_NUM_THREADS=8 ../.venv/bin/python scripts/theory/exp_nuisance.py"
L=stageA/logs/nuisance
for c in n050 n075 n150 n200 d10 d40 d60; do
  $PY build $c > $L/build_$c.log 2>&1 &
done
wait
for c in n050 n075 n150 n200 d10 d40 d60; do
  [ -f stageA/nuisance/$c/index.json ] || { echo "build $c failed" > $L/FAILED; exit 1; }
done
( for c in n050 n075 n150 n200; do CUDA_VISIBLE_DEVICES=6 $PY eval $c > $L/eval_$c.log 2>&1; echo "$c $?" >> $L/done; done ) &
( for c in static d10 d40 d60; do CUDA_VISIBLE_DEVICES=7 $PY eval $c > $L/eval_$c.log 2>&1; echo "$c $?" >> $L/done; done ) &
( CUDA_VISIBLE_DEVICES=6 $PY eval base > $L/eval_base.log 2>&1; echo "base $?" >> $L/done ) &
wait
CUDA_VISIBLE_DEVICES=6 $PY latency > $L/latency.log 2>&1; echo "latency $?" >> $L/done
echo finished > $L/FINISHED
