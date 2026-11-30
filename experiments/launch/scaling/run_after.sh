#!/bin/bash
# After the scaling queue: (1) SimCLR tau 0.5 on the open-set scaling axis B; (2) SimCLR tau 0.5 trained on
# IBL with our views (weak), evaluated with eval_ibl, diag_ibl_identity and the fixed-scale location block.
cd "$(dirname "$0")/../.."   # experiments/ (the scripts expect it as working directory)
L=stageA/logs/scaling
export OPENBLAS_NUM_THREADS=16
until grep -q SCALING_DONE $L/progress.txt; do sleep 60; done
echo "$(date +%T) start after-queue" >> $L/progress.txt
JOBS=()
for s in 0 1 2; do for n in 1 2 4 8; do JOBS+=("B|$n $s simclr"); done; JOBS+=("IBL|$s"); done
lane(){ local gpu=$1 k=$2 i=0
  for j in "${JOBS[@]}"; do
    if (( i % 5 == k )); then IFS='|' read kind args <<< "$j"
      if [ "$kind" = B ]; then
        CUDA_VISIBLE_DEVICES=$gpu env -u LD_LIBRARY_PATH ../.venv/bin/python -u scripts/exp_data_scaling.py B $args > "$L/B_${args// /_}.log" 2>&1
      else
        CUDA_VISIBLE_DEVICES=$gpu env -u LD_LIBRARY_PATH ../.venv/bin/python -u scripts/ibl/train_ibl.py simclr weak $args --tau 0.5 --extra tau05 > "$L/ibl_simclr_tau05_s$args.log" 2>&1
      fi
      echo "$(date +%T) done $kind $args (exit $?)" >> $L/progress.txt
    fi; i=$((i+1)); done; }
for k in 0 1 2; do lane 6 $k & done
for k in 3 4; do lane 7 $k & done
wait
N="simclr_weak_tau05_s0 simclr_weak_tau05_s1 simclr_weak_tau05_s2"
CUDA_VISIBLE_DEVICES=6 env -u LD_LIBRARY_PATH ../.venv/bin/python -u scripts/ibl/eval_ibl.py $N > $L/ibl_simclr_eval.log 2>&1 &
CUDA_VISIBLE_DEVICES= env -u LD_LIBRARY_PATH ../.venv/bin/python -u scripts/arcface/diag_ibl_identity.py $N > $L/ibl_simclr_diag.log 2>&1 &
CUDA_VISIBLE_DEVICES=7 env -u LD_LIBRARY_PATH ../.venv/bin/python -u scripts/loc_fixed_scale.py > $L/loc_fixed_scale.log 2>&1 &
wait
echo "$(date +%T) AFTER_DONE" >> $L/progress.txt
