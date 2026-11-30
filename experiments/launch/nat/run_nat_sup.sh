#!/bin/bash
# Supervised NAT (drifting simulation, labels) and two hybrid transfer runs (simulated supervised NAT + IBL):
#   joint_fprsphere_l1       : sim supervised NAT + IBL VICReg
#   joint_fprsphere_nat_l1   : sim supervised NAT + IBL NAT (Hungarian), shared projector and sphere, same loss
# 2 lanes per GPU on GPUs 4 and 7; evaluation after the first NAT batch (run_nat.sh) has finished.
cd "$(dirname "$0")/../.."   # experiments/ (the scripts expect it as working directory)
L=stageA/logs/nat
export OPENBLAS_NUM_THREADS=8
P=$L/progress_sup.txt
echo "$(date +%T) start" >> $P
sup(){ CUDA_VISIBLE_DEVICES=$1 env -u LD_LIBRARY_PATH ../.venv/bin/python -u stage_a.py --method fpr-sphere --origins com \
         --seeds $2 --epochs 30 --aug-weak --tag natsup > $L/natsup_s$2.log 2>&1; echo "$(date +%T) done natsup s$2 (exit $?)" >> $P; }
joint(){ CUDA_VISIBLE_DEVICES=$1 env -u LD_LIBRARY_PATH ../.venv/bin/python -u scripts/arcface/train_joint.py $2 --sup fpr-sphere \
         --real $3 > $L/joint_fprsphere_$3_s$2.log 2>&1; echo "$(date +%T) done joint $3 s$2 (exit $?)" >> $P; }
( joint 4 0 vicreg; joint 4 1 vicreg ) &
( joint 4 2 vicreg; sup 4 0; sup 4 1; sup 4 2 ) &
( joint 7 0 nat; joint 7 1 nat ) &
( joint 7 2 nat ) &
wait
echo "$(date +%T) TRAIN_DONE" >> $P
until grep -q NAT_DONE $L/progress.txt; do sleep 60; done
CUDA_VISIBLE_DEVICES=4 env -u LD_LIBRARY_PATH ../.venv/bin/python -u scripts/exp_fair_eval.py > $L/fair_eval_sup.log 2>&1
echo "$(date +%T) FAIR_DONE (exit $?)" >> $P
CUDA_VISIBLE_DEVICES=4 env -u LD_LIBRARY_PATH ../.venv/bin/python -u scripts/loc_fixed_scale.py > $L/loc_fixed_scale_sup.log 2>&1
echo "$(date +%T) LOC_DONE (exit $?)" >> $P
CUDA_VISIBLE_DEVICES=7 env -u LD_LIBRARY_PATH ../.venv/bin/python -u scripts/exp_linear_probe.py > $L/linear_probe_sup.log 2>&1
echo "$(date +%T) PROBE_DONE (exit $?)" >> $P
names=$(for r in fprsphere fprsphere_nat; do for s in 0 1 2; do echo joint_${r}_l1_s$s; done; done)
CUDA_VISIBLE_DEVICES=7 env -u LD_LIBRARY_PATH ../.venv/bin/python -u scripts/ibl/eval_ibl.py $names > $L/eval_ibl_sup.log 2>&1
echo "$(date +%T) SUP_DONE (exit $?)" >> $P
