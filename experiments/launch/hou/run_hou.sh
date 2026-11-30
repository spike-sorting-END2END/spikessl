#!/bin/bash
# HOU (held-out units) test: train on group A units only, evaluate on A and B. GPU 1 = rand, GPU 2 = depth.
cd "$(dirname "$0")/../.."   # experiments/ (the scripts expect it as working directory)
PY=../.venv/bin/python; L=stageA/logs/hou
q() {  # $1 gpu, $2 split
  E="env -u LD_LIBRARY_PATH CUDA_VISIBLE_DEVICES=$1"
  for s in 0 1 2; do
    $E $PY scripts/ibl/train_ibl.py vicreg weak $s --hou-split $2 --epochs 60 > $L/train_$2_vicreg_s$s.log 2>&1
  done
  for s in 0 1 2; do
    $E $PY scripts/arcface/train_joint.py $s --sup supcon --hou-split $2 > $L/train_$2_joint_s$s.log 2>&1
  done
  $E $PY scripts/ibl/hou_eval.py $2 hou_$2_vicreg_weak_s{0,1,2} hou_$2_joint_supcon_l1_s{0,1,2} \
      vicreg_weak_s{0,1,2} joint_supcon_l1_s{0,1,2} > $L/eval_$2.log 2>&1
  echo "HOU_$2_DONE"
}
q 1 rand &
q 2 depth &
wait
echo HOU_ALL_DONE
