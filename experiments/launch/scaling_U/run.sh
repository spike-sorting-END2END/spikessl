#!/bin/bash
# B3 (plan 2026-11-22): units vs spikes per unit, total spikes fixed; 3 workers on GPU 6 and 3 on GPU 7
cd "$(dirname "$0")/../.."   # experiments/ (the scripts expect it as working directory)
i=0
for n in 757 380 190 95 48 24; do for s in 0 1 2; do
  g=$([ $((i % 2)) -eq 0 ] && echo 6 || echo 7); i=$((i+1)); echo "$g $n $s"
done; done | xargs -P 6 -L 1 bash -c 'CUDA_VISIBLE_DEVICES=$0 env -u LD_LIBRARY_PATH ../.venv/bin/python scripts/exp_data_scaling.py U $1 $2 > stageA/logs/scaling_U/U_n$1_s$2.log 2>&1'
echo ALL_U_DONE
