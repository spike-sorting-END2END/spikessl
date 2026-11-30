#!/bin/bash
# Augmentation x objective (AUGX) and leave-one-out (LOO), simulated drifting session, com origin.
# docs/notes/aaai-neuroai-workshop.md. 6 lanes: 3 on GPU 6, 3 on GPU 7.
cd "$(dirname "$0")/../.."   # experiments/ (the scripts expect it as working directory)
L=stageA/logs/augx
JOBS=()
for s in 0 1 2; do for set in nopos ceed; do
  for m in vicreg lejepa dino simclr; do JOBS+=("$m|$s|cmp6aug$set|--aug-set $set"); done
  JOBS+=("simclr|$s|cmp6tau05aug$set|--aug-set $set --tau 0.5")
done; done
for s in 0 1; do for d in drift originnoise noise amp jitter collision cropoffset; do
  for m in vicreg lejepa simclr; do JOBS+=("$m|$s|cmp6drop$d|--aug-drop $d"); done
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
echo "$(date +%T) AUGX_DONE (exit $?)" >> $L/progress.txt
