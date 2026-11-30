#!/bin/bash
# AUGX without channel-coordinate input (stage_a --no-coords): removes the coordinate-fingerprint shortcut.
# 5 objectives x {full, nopos, ceed} x 3 seeds = 45 runs. docs/notes/aaai-neuroai-workshop.md §6.1.
cd "$(dirname "$0")/../.."   # experiments/ (the scripts expect it as working directory)
L=stageA/logs/augnc
export OPENBLAS_NUM_THREADS=16
JOBS=()
for s in 0 1 2; do for set in "" nopos ceed; do
  a="--no-coords"; [ -n "$set" ] && a="$a --aug-set $set"; t=${set:+aug$set}
  for m in vicreg lejepa dino simclr; do JOBS+=("$m|$s|cmp6nc$t|$a"); done
  JOBS+=("simclr|$s|cmp6tau05nc$t|$a --tau 0.5")
done; done
lane(){ local gpu=$1 k=$2 i=0
  for j in "${JOBS[@]}"; do
    if (( i % 6 == k )); then IFS='|' read m s tag args <<< "$j"
      CUDA_VISIBLE_DEVICES=$gpu env -u LD_LIBRARY_PATH ../.venv/bin/python -u stage_a.py --method $m --origins com \
        --seeds $s --tag $tag --workers 4 $args > $L/${m}_s${s}_${tag}.log 2>&1
      echo "$(date +%T) done $m s$s $tag (exit $?)" >> $L/progress.txt
    fi; i=$((i+1)); done; }
echo "$(date +%T) start ${#JOBS[@]} jobs" >> $L/progress.txt
for k in 0 1 2; do lane 6 $k & done
for k in 3 4 5; do lane 7 $k & done
wait
echo "$(date +%T) TRAIN DONE" >> $L/progress.txt
CUDA_VISIBLE_DEVICES=6 env -u LD_LIBRARY_PATH ../.venv/bin/python scripts/exp_fair_eval.py > $L/fair_eval.log 2>&1
echo "$(date +%T) AUGNC_DONE (exit $?)" >> $L/progress.txt
