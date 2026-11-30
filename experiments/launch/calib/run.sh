#!/bin/bash
# E1 (docs/notes/2026-11-27_plan.md): calibration duration x start x steps, 3 seeds; dynamic queue, 3 lanes on GPUs 6 and 7.
cd "$(dirname "$0")/../.."   # experiments/ (the scripts expect it as working directory)
L=stageA/logs/calib
export OPENBLAS_NUM_THREADS=8
echo "$(date '+%m-%d %T') start" >> $L/progress.txt
echo 0 > $L/next.txt
N=$(wc -l < $L/queue.txt)
lane(){ local gpu=$1
  while true; do
    i=$(flock $L/next.lock bash -c "i=\$(cat $L/next.txt); echo \$((i+1)) > $L/next.txt; echo \$i")
    (( i >= N )) && break
    line=$(sed -n "$((i+1))p" $L/queue.txt); name=${line%%|*}; cmd=${line#*|}
    CUDA_VISIBLE_DEVICES=$gpu env -u LD_LIBRARY_PATH ../.venv/bin/python -u $cmd > "$L/$name.log" 2>&1
    echo "$(date '+%m-%d %T') done $name (exit $?)" >> $L/progress.txt
  done; }
for k in 0 1 2; do lane 6 & done
for k in 0 1 2; do lane 7 & done
wait
CUDA_VISIBLE_DEVICES=6 env -u LD_LIBRARY_PATH ../.venv/bin/python -u scripts/exp_calibration.py latency > $L/latency.log 2>&1
echo "$(date '+%m-%d %T') latency (exit $?)" >> $L/progress.txt
echo "$(date '+%m-%d %T') CALIB_DONE" >> $L/progress.txt
