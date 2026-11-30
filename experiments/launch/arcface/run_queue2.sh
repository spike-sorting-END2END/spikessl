#!/bin/bash
# Joint training WITHOUT the anti-collapse terms on the real data (IBL VICReg = invariance only).
# Starts when the first queue's training is done (GPU memory), 3 seeds in parallel, then both evaluations.
cd "$(dirname "$0")/../.."   # experiments/ (the scripts expect it as working directory)
PY="../.venv/bin/python"; L=stageA/logs/arcface
until grep -q "TRAIN DONE" $L/progress.txt 2>/dev/null; do sleep 60; done
jinv() { env -u LD_LIBRARY_PATH CUDA_VISIBLE_DEVICES=$1 $PY scripts/arcface/train_joint.py $2 --inv-only > $L/train_joint_inv_s$2.log 2>&1
         echo "$(date +%H:%M:%S) done joint-inv s$2 (exit $?)" >> $L/progress2.txt; }
jinv 1 0 & jinv 2 1 & jinv 2 2 &
wait
until grep -q "EVAL IBL DONE" $L/progress.txt 2>/dev/null; do sleep 60; done     # results files are shared
env -u LD_LIBRARY_PATH CUDA_VISIBLE_DEVICES=1 $PY scripts/arcface/eval_open_set.py > $L/eval_sim2.log 2>&1
echo "EVAL SIM DONE (exit $?)" >> $L/progress2.txt
env -u LD_LIBRARY_PATH CUDA_VISIBLE_DEVICES=1 $PY scripts/ibl/eval_ibl.py joint_inv_l1_s0 joint_inv_l1_s1 joint_inv_l1_s2 > $L/eval_ibl2.log 2>&1
echo "EVAL IBL DONE (exit $?)" >> $L/progress2.txt
