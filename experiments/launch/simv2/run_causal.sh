#!/bin/bash
# Causal test (docs/notes/sim_v2.md): joint SupCon with the IBL-matched simulation v2.
# Starts on each GPU after that GPU's HOU queue (stageA/logs/hou/run_hou.sh) has finished.
cd "$(dirname "$0")/../.."   # experiments/ (the scripts expect it as working directory)
PY=../.venv/bin/python; L=stageA/logs/simv2; H=stageA/logs/hou/run_hou.out
wait_for() { until grep -q "$1" $H; do sleep 60; done; }
j() { env -u LD_LIBRARY_PATH CUDA_VISIBLE_DEVICES=$1 PYTHONUNBUFFERED=1 $PY scripts/arcface/train_joint.py $2 --sup supcon --sim v2 $3 > $4 2>&1; }
(
  wait_for HOU_rand_DONE
  j 1 0 "" $L/train_joint_simv2_s0.log
  j 1 1 "" $L/train_joint_simv2_s1.log
  for s in 0 1 2; do j 1 $s "--hou-split rand" $L/train_hou_rand_joint_simv2_s$s.log; done
  echo GPU1_TRAIN_DONE
) &
(
  wait_for HOU_depth_DONE
  j 2 2 "" $L/train_joint_simv2_s2.log
  for s in 0 1 2; do j 2 $s "--hou-split depth" $L/train_hou_depth_joint_simv2_s$s.log; done
  echo GPU2_TRAIN_DONE
) &
wait
E="env -u LD_LIBRARY_PATH CUDA_VISIBLE_DEVICES=1 PYTHONUNBUFFERED=1"
$E $PY scripts/ibl/eval_ibl.py joint_supcon_l1_simv2_s{0,1,2} > $L/eval_ibl_simv2.log 2>&1 &
CUDA_VISIBLE_DEVICES=2 env -u LD_LIBRARY_PATH PYTHONUNBUFFERED=1 $PY scripts/ibl/hou_eval.py rand hou_rand_joint_supcon_l1_simv2_s{0,1,2} > $L/hou_eval_rand_simv2.log 2>&1 &
wait
CUDA_VISIBLE_DEVICES=2 env -u LD_LIBRARY_PATH PYTHONUNBUFFERED=1 $PY scripts/ibl/hou_eval.py depth hou_depth_joint_supcon_l1_simv2_s{0,1,2} > $L/hou_eval_depth_simv2.log 2>&1 &
$E $PY scripts/ibl/hard_case_breakdown.py vicreg_weak_s{0,1,2} joint_supcon_l1_s{0,1,2} joint_supcon_l1_simv2_s{0,1,2} > $L/hard_case.log 2>&1 &
wait
echo CAUSAL_DONE
