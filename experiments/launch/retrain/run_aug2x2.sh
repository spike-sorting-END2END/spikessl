#!/bin/bash
# 2x2 augmentation ablation for VICReg: strength (default / mild) x local-view size (40um,10ch / 70um,16ch).
cd "$(dirname "$0")/../.."   # experiments/ (the scripts expect it as working directory)
L=stageA/logs/retrain
run(){ CUDA_VISIBLE_DEVICES=$1 env -u LD_LIBRARY_PATH ../.venv/bin/python stage_a.py --method vicreg --origins com --seeds $2 \
        --tag $3 --workers 4 $4 > $L/vicreg_s$2_$3.log 2>&1; echo "$(date +%T) done vicreg s$2 $3 (exit $?)" >> $L/progress.txt; }
( run 1 0 cmp6locL --aug-local-large; run 1 2 cmp6locL --aug-local-large ) &
( run 1 1 cmp6locL --aug-local-large; run 1 0 cmp6mild --aug-mild ) &
( run 2 1 cmp6mild --aug-mild; run 2 2 cmp6mild --aug-mild ) &
wait
echo "$(date +%T) AUG2x2 DONE" >> $L/progress.txt
env -u LD_LIBRARY_PATH CUDA_VISIBLE_DEVICES=1 ../.venv/bin/python scripts/exp_fair_eval.py > stageA/logs/loc/fair_aug2x2.log 2>&1
echo "$(date +%T) AUG2x2 EVAL DONE (exit $?)" >> $L/progress.txt
