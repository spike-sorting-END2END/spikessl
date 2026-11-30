#!/bin/bash
# Low-K SIGReg dose-response: 3 subsets of 10 units x lambda {0.01,0.05,0.1,0.2,0.5} (scripts/exp_lowk_lambda.py)
cd "$(dirname "$0")/../.."   # experiments/ (the scripts expect it as working directory)
L=stageA/logs/lowk
export OPENBLAS_NUM_THREADS=16
JOBS=()
for s in 0 1 2; do for lam in 0.01 0.05 0.1 0.2 0.5; do
  [ "$s" = 0 ] && [ "$lam" = 0.05 ] && continue; JOBS+=("$s|$lam"); done; done
lane(){ local gpu=$1 k=$2 i=0
  for j in "${JOBS[@]}"; do
    if (( i % 6 == k )); then IFS='|' read s lam <<< "$j"
      CUDA_VISIBLE_DEVICES=$gpu env -u LD_LIBRARY_PATH ../.venv/bin/python -u scripts/exp_lowk_lambda.py --subset $s --lam $lam \
        > $L/s${s}_lam${lam}.log 2>&1
      echo "$(date +%T) done s$s lam$lam (exit $?)" >> $L/progress.txt
    fi; i=$((i+1)); done; }
echo "$(date +%T) start ${#JOBS[@]} jobs" >> $L/progress.txt
for k in 0 1 2; do lane 6 $k & done
for k in 3 4 5; do lane 7 $k & done
wait
echo "$(date +%T) LOWK_DONE" >> $L/progress.txt
