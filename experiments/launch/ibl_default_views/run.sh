#!/bin/bash
# Default-view counterparts on IBL of the main-table objectives (SimCLR tau 0.5, LeJEPA, DINO); 3 seeds on GPUs 6, 7.
cd "$(dirname "$0")/../.."   # experiments/ (the scripts expect it as working directory)
L=stageA/logs/ibl_default_views; P=$L/progress.txt
job() { local gpu=$1 m=$2 s=$3; shift 3
  CUDA_VISIBLE_DEVICES=$gpu env -u LD_LIBRARY_PATH ../.venv/bin/python scripts/ibl/train_ibl.py $m default $s "$@" > $L/train_${m}_s$s.log 2>&1
  echo "$(date +%T) done $m default s$s $* (exit $?)" >> $P; }
( job 6 simclr 0 --tau 0.5 --extra tau05; job 6 simclr 1 --tau 0.5 --extra tau05; job 6 lejepa 0; job 6 lejepa 2; job 6 dino 1 ) &
( job 7 simclr 2 --tau 0.5 --extra tau05; job 7 lejepa 1; job 7 dino 0; job 7 dino 2 ) &
wait; echo "$(date +%T) TRAIN_DONE" >> $P
N=$(for m in simclr_default_tau05 lejepa_default dino_default; do for s in 0 1 2; do echo -n "${m}_s$s "; done; done)
CUDA_VISIBLE_DEVICES=6 OPENBLAS_NUM_THREADS=16 env -u LD_LIBRARY_PATH ../.venv/bin/python scripts/ibl/eval_ibl.py $N > $L/eval_ibl.log 2>&1
echo "$(date +%T) EVAL_DONE (exit $?)" >> $P
CUDA_VISIBLE_DEVICES=6 OPENBLAS_NUM_THREADS=16 env -u LD_LIBRARY_PATH ../.venv/bin/python scripts/loc_fixed_scale.py > $L/loc.log 2>&1
echo "$(date +%T) ALL_DONE (exit $?)" >> $P
