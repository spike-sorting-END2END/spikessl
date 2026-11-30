#!/bin/bash
# plan 2026-11-22 (b) B2: open-set grid, n recordings x width x steps (exp_data_scaling.py B2); 3 seeds;
# dynamic queue (longest first), 3 lanes per GPU on GPUs 6 and 7.
cd "$(dirname "$0")/../.."   # experiments/ (the scripts expect it as working directory)
L=stageA/logs/scaling_B2
export OPENBLAS_NUM_THREADS=8
echo "$(date +%T) start" >> $L/progress.txt
JOBS=()
for s in 0 1 2; do for n in 16 8 1; do JOBS+=("$n 256 32520 $s vicreg" "$n 128 32520 $s vicreg"); done; done
for s in 0 1 2; do for n in 16 8 4 2 1; do JOBS+=("$n 512 10840 $s vicreg"); done; done
for s in 0 1 2; do for n in 16 8 4 2 1; do JOBS+=("$n 256 10840 $s vicreg" "$n 64 10840 $s vicreg"); done
  JOBS+=("16 128 10840 $s vicreg" "16 128 10840 $s simclr" "16 128 10840 $s supcon"); done
for s in 0 1 2; do for n in 16 8 1; do JOBS+=("$n 256 3613 $s vicreg" "$n 128 3613 $s vicreg"); done; done
for s in 0 1 2; do for n in 8 4 2 1; do for m in vicreg simclr supcon; do JOBS+=("$n 128 10840 $s $m"); done; done; done
printf '%s\n' "${JOBS[@]}" > $L/queue.txt; echo 0 > $L/next.txt
N=${#JOBS[@]}
lane(){ local gpu=$1
  while true; do
    i=$(flock $L/next.lock bash -c "i=\$(cat $L/next.txt); echo \$((i+1)) > $L/next.txt; echo \$i")
    (( i >= N )) && break
    j=$(sed -n "$((i+1))p" $L/queue.txt); set -- $j
    CUDA_VISIBLE_DEVICES=$gpu env -u LD_LIBRARY_PATH ../.venv/bin/python -u scripts/exp_data_scaling.py B2 $j \
      > "$L/B2_$5_n$1_d$2_t$3_s$4.log" 2>&1
    echo "$(date +%T) done B2 $j (exit $?)" >> $L/progress.txt
  done; }
for k in 0 1 2; do lane 6 & done
for k in 0 1 2; do lane 7 & done
wait
echo "$(date +%T) B2_DONE" >> $L/progress.txt
