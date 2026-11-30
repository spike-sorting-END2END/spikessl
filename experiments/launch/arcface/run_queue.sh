#!/bin/bash
# Open-set + sim-to-real queue: 5 streams on GPUs 1 and 2, then both evaluations.
cd "$(dirname "$0")/../.."   # experiments/ (the scripts expect it as working directory)
PY="../.venv/bin/python"; L=stageA/logs/arcface
run() { env -u LD_LIBRARY_PATH CUDA_VISIBLE_DEVICES=$1 $PY scripts/arcface/train_open_set.py $2 $3 > $L/train_$2_s$3.log 2>&1
        echo "$(date +%H:%M:%S) done $2 s$3 (exit $?)" >> $L/progress.txt; }
joint() { env -u LD_LIBRARY_PATH CUDA_VISIBLE_DEVICES=$1 $PY scripts/arcface/train_joint.py $2 > $L/train_joint_s$2.log 2>&1
        echo "$(date +%H:%M:%S) done joint s$2 (exit $?)" >> $L/progress.txt; }
env -u LD_LIBRARY_PATH $PY scripts/arcface/build_sim_train.py --index >> $L/progress.txt 2>&1
( run 1 arcface 0; run 1 arcface 2 ) &
( run 1 vicreg 0; joint 1 0 ) &
( run 2 arcface 1; joint 2 1 ) &
( run 2 vicreg 1; run 2 vicreg 2 ) &
( joint 2 2 ) &
wait
echo "TRAIN DONE" >> $L/progress.txt
# simulation-only encoders evaluated zero-shot on IBL (eval_ibl reads stageA/ibl_runs/<name>/encoder.pt)
for s in 0 1 2; do
  mkdir -p stageA/ibl_runs/simarcface_s$s stageA/ibl_runs/simvicreg_s$s
  ln -sf ../../arcface_runs/arcface_s$s/encoder.pt stageA/ibl_runs/simarcface_s$s/encoder.pt
  ln -sf ../../arcface_runs/vicreg_s$s/encoder.pt stageA/ibl_runs/simvicreg_s$s/encoder.pt
done
env -u LD_LIBRARY_PATH CUDA_VISIBLE_DEVICES=1 $PY scripts/arcface/eval_open_set.py > $L/eval_sim.log 2>&1
echo "EVAL SIM DONE (exit $?)" >> $L/progress.txt
env -u LD_LIBRARY_PATH CUDA_VISIBLE_DEVICES=1 $PY scripts/ibl/eval_ibl.py simarcface_s0 simarcface_s1 simarcface_s2 \
  simvicreg_s0 simvicreg_s1 simvicreg_s2 joint_l1_s0 joint_l1_s1 joint_l1_s2 > $L/eval_ibl.log 2>&1
echo "EVAL IBL DONE (exit $?)" >> $L/progress.txt
