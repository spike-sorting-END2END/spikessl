#!/bin/bash
# Data-size scaling (scripts/exp_data_scaling.py): A transductive fraction, B open-set number of recordings.
cd "$(dirname "$0")/../.."   # experiments/ (the scripts expect it as working directory)
L=stageA/logs/scaling
export OPENBLAS_NUM_THREADS=16
JOBS=()
for s in 0 1 2; do
  for n in 1 2 4; do for m in vicreg supcon; do JOBS+=("B $n $s $m"); done; done
  for f in 0.0625 0.125 0.25 0.5; do JOBS+=("A $f $s"); done
  [ $s != 0 ] && JOBS+=("A 1 $s"); for m in vicreg supcon; do JOBS+=("B 8 $s $m"); done
done
lane(){ local gpu=$1 k=$2 i=0
  for j in "${JOBS[@]}"; do
    if (( i % 6 == k )); then
      CUDA_VISIBLE_DEVICES=$gpu env -u LD_LIBRARY_PATH ../.venv/bin/python -u scripts/exp_data_scaling.py $j > "$L/${j// /_}.log" 2>&1
      echo "$(date +%T) done $j (exit $?)" >> $L/progress.txt
    fi; i=$((i+1)); done; }
echo "$(date +%T) start ${#JOBS[@]} jobs" >> $L/progress.txt
for k in 0 1 2; do lane 6 $k & done
for k in 3 4 5; do lane 7 $k & done
wait
echo "$(date +%T) SCALING_DONE" >> $L/progress.txt
