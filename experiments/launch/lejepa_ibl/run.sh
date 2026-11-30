#!/bin/bash
# Standard LeJEPA (lambda 0.05) on IBL with the VICReg-LV views; 3 seeds on GPUs 4 and 7, then evaluation.
cd "$(dirname "$0")/../.."   # experiments/ (the scripts expect it as working directory)
L=stageA/logs/lejepa_ibl
P=$L/progress.txt
lane() { local gpu=$1; shift; for s in "$@"; do
  CUDA_VISIBLE_DEVICES=$gpu env -u LD_LIBRARY_PATH ../.venv/bin/python scripts/ibl/train_ibl.py lejepa weak $s > $L/train_s$s.log 2>&1
  echo "$(date +%T) done lejepa_weak s$s (exit $?)" >> $P; done; }
lane 4 0 1 & lane 7 2 & wait
echo "$(date +%T) TRAIN_DONE" >> $P
CUDA_VISIBLE_DEVICES=4 OPENBLAS_NUM_THREADS=16 env -u LD_LIBRARY_PATH ../.venv/bin/python scripts/ibl/eval_ibl.py lejepa_weak_s0 lejepa_weak_s1 lejepa_weak_s2 > $L/eval_ibl.log 2>&1
echo "$(date +%T) EVAL_DONE (exit $?)" >> $P
CUDA_VISIBLE_DEVICES=4 OPENBLAS_NUM_THREADS=16 env -u LD_LIBRARY_PATH ../.venv/bin/python scripts/loc_fixed_scale.py > $L/loc.log 2>&1
echo "$(date +%T) ALL_DONE (exit $?)" >> $P
