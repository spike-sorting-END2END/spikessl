#!/bin/bash
cd "$(dirname "$0")/../.."   # experiments/ (the scripts expect it as working directory)
L=stageA/logs/retrain
run(){ CUDA_VISIBLE_DEVICES=$1 env -u LD_LIBRARY_PATH ../.venv/bin/python scripts/baselines/train_huidurep.py --seed $2 --retrain > $L/huidurep_s$2.log 2>&1; echo "$(date +%T) done huidurep s$2 (exit $?) [rerun]" >> $L/progress.txt; }
( run 1 0; run 1 2; run 1 4 ) &
( run 2 1; run 2 3 ) &
wait
echo "$(date +%T) HUIDUREP RERUN DONE" >> $L/progress.txt
env -u LD_LIBRARY_PATH CUDA_VISIBLE_DEVICES=1 ../.venv/bin/python scripts/exp_fair_eval.py > stageA/logs/loc/fair_final.log 2>&1
echo "$(date +%T) FINAL EVAL DONE (exit $?)" >> $L/progress.txt
