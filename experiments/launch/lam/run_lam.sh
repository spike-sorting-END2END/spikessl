#!/bin/bash
# SIGReg weight dose-response (paper §3.3): lejepa lambda in {0.01,0.02,0.1,0.2,0.5,1.0} x 3 seeds
# (lambda 0.05 = the existing cmp6 runs). Default cmp6 augmentations, coordinates on.
cd "$(dirname "$0")/../.."   # experiments/ (the scripts expect it as working directory)
L=stageA/logs/lam
export OPENBLAS_NUM_THREADS=16
JOBS=()
for s in 0 1 2; do for lam in 0.01 0.02 0.1 0.2 0.5 1.0; do
  JOBS+=("$s|cmp6lam${lam/./}|--lamb $lam"); done; done
lane(){ local gpu=$1 k=$2 i=0
  for j in "${JOBS[@]}"; do
    if (( i % 6 == k )); then IFS='|' read s tag args <<< "$j"
      CUDA_VISIBLE_DEVICES=$gpu env -u LD_LIBRARY_PATH ../.venv/bin/python -u stage_a.py --method lejepa --origins com \
        --seeds $s --tag $tag --workers 4 $args > $L/lejepa_s${s}_${tag}.log 2>&1
      echo "$(date +%T) done lejepa s$s $tag (exit $?)" >> $L/progress.txt
    fi; i=$((i+1)); done; }
echo "$(date +%T) start ${#JOBS[@]} jobs" >> $L/progress.txt
for k in 0 1 2; do lane 6 $k & done
for k in 3 4 5; do lane 7 $k & done
wait
echo "$(date +%T) TRAIN DONE" >> $L/progress.txt
CUDA_VISIBLE_DEVICES=6 env -u LD_LIBRARY_PATH ../.venv/bin/python scripts/exp_fair_eval.py > $L/fair_eval.log 2>&1
echo "$(date +%T) FAIR_EVAL DONE (exit $?)" >> $L/progress.txt
