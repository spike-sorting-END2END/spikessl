#!/bin/bash
# LocaLeJEPA (arXiv:2610.28458): K in {1, 4, 16} at batch 256, and K=16 at batch 1024; 3 seeds each.
cd "$(dirname "$0")/../.."   # experiments/ (the scripts expect it as working directory)
L=stageA/logs/retrain
jobs=()
for s in 0 1 2; do jobs+=("1 $s cmp6locaK1 256" "4 $s cmp6locaK4 256" "16 $s cmp6locaK16 256" "16 $s cmp6locaK16b1024 1024"); done
stream() {   # $1 gpu, $2 stream index 0..3
  local i=0
  for j in "${jobs[@]}"; do
    if [ $((i % 4)) -eq $2 ]; then
      set -- $1 $2 $j
      CUDA_VISIBLE_DEVICES=$1 env -u LD_LIBRARY_PATH ../.venv/bin/python stage_a.py --method localejepa --loca-k $3 \
        --origins com --seeds $4 --tag $5 --batch-size $6 --workers 4 > $L/localejepa_s${4}_${5}.log 2>&1
      echo "$(date +%T) done localejepa s$4 $5 (exit $?)" >> $L/progress.txt
    fi
    i=$((i + 1))
  done
}
stream 1 0 & stream 1 1 & stream 2 2 & stream 2 3 &
wait
echo "$(date +%T) LOCALEJEPA DONE" >> $L/progress.txt
env -u LD_LIBRARY_PATH CUDA_VISIBLE_DEVICES=1 ../.venv/bin/python scripts/exp_fair_eval.py > stageA/logs/loc/fair_localejepa.log 2>&1
echo "$(date +%T) LOCALEJEPA EVAL DONE (exit $?)" >> $L/progress.txt
