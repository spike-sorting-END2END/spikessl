#!/bin/bash
# plan 2026-11-22 (b) B1: transductive grid, width x budget x fraction (exp_data_scaling.py G); 3 seeds;
# dynamic queue (longest first), 3 lanes per GPU on GPUs 6 and 7.
cd "$(dirname "$0")/../.."   # experiments/ (the scripts expect it as working directory)
L=stageA/logs/scaling_G
export OPENBLAS_NUM_THREADS=8
echo "$(date +%T) start" >> $L/progress.txt
JOBS=()
for s in 0 1 2; do JOBS+=("512 90 1 $s" "512 90 0.0625 $s"); done
for s in 0 1 2; do JOBS+=("256 90 1 $s" "256 90 0.0625 $s" "64 90 1 $s" "64 90 0.0625 $s" "128 90 0.0625 $s"
                          "512 30 1 $s" "512 30 0.0625 $s"); done
for s in 0 1 2; do JOBS+=("256 30 0.0625 $s" "64 30 0.0625 $s" "512 10 1 $s" "512 10 0.0625 $s"
                          "256 10 1 $s" "256 10 0.0625 $s" "64 10 1 $s" "64 10 0.0625 $s" "128 10 0.0625 $s"); done
for s in 0 1 2; do JOBS+=("128 10 1 $s" "128 30 1 $s" "128 90 1 $s" "64 30 1 $s" "256 30 1 $s" "128 30 0.0625 $s"); done
printf '%s\n' "${JOBS[@]}" > $L/queue.txt; echo 0 > $L/next.txt
N=${#JOBS[@]}
lane(){ local gpu=$1
  while true; do
    i=$(flock $L/next.lock bash -c "i=\$(cat $L/next.txt); echo \$((i+1)) > $L/next.txt; echo \$i")
    (( i >= N )) && break
    j=$(sed -n "$((i+1))p" $L/queue.txt); set -- $j
    CUDA_VISIBLE_DEVICES=$gpu env -u LD_LIBRARY_PATH ../.venv/bin/python -u scripts/exp_data_scaling.py G $j \
      > "$L/G_d$1_e$2_f$3_s$4.log" 2>&1
    echo "$(date +%T) done G $j (exit $?)" >> $L/progress.txt
  done; }
for k in 0 1 2; do lane 6 & done
for k in 0 1 2; do lane 7 & done
wait
echo "$(date +%T) G_DONE" >> $L/progress.txt
