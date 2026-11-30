#!/bin/bash
# cross-mouse pre-test (scripts/ibl/cross_mouse.py): 6 training sets x 3 seeds + 2 references; dynamic queue,
# 3 lanes per GPU on GPUs 6 and 7; each job trains (if needed) then evaluates.
cd "$(dirname "$0")/../.."   # experiments/ (the scripts expect it as working directory)
L=stageA/logs/xmouse
export OPENBLAS_NUM_THREADS=8
echo "$(date +%T) start" >> $L/progress.txt
JOBS=()
for s in 0 1 2; do for t in A B A1 A2 B1 B2; do JOBS+=("$t $s"); done; done
for s in 0 1 2; do JOBS+=("all400 $s" "sim $s"); done
printf '%s\n' "${JOBS[@]}" > $L/queue.txt; echo 0 > $L/next.txt
N=${#JOBS[@]}
lane(){ local gpu=$1
  while true; do
    i=$(flock $L/next.lock bash -c "i=\$(cat $L/next.txt); echo \$((i+1)) > $L/next.txt; echo \$i")
    (( i >= N )) && break
    set -- $(sed -n "$((i+1))p" $L/queue.txt)
    {
      if [[ $1 != all400 && $1 != sim ]]; then
        CUDA_VISIBLE_DEVICES=$gpu env -u LD_LIBRARY_PATH ../.venv/bin/python -u scripts/ibl/cross_mouse.py train $1 $2
      fi
      CUDA_VISIBLE_DEVICES=$gpu env -u LD_LIBRARY_PATH ../.venv/bin/python -u scripts/ibl/cross_mouse.py eval $1 $2
    } > "$L/$1_s$2.log" 2>&1
    echo "$(date +%T) done $1 s$2 (exit $?)" >> $L/progress.txt
  done; }
for k in 0 1 2; do lane 6 & done
for k in 0 1 2; do lane 7 & done
wait
../.venv/bin/python scripts/ibl/cross_mouse.py summary > $L/summary.txt 2>&1
echo "$(date +%T) XMOUSE_DONE" >> $L/progress.txt
