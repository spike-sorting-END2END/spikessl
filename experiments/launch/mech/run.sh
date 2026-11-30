#!/bin/bash
# X2-X4 queue: 4 lanes on each of GPUs 6 and 7 (flock on next.txt).
cd "$(dirname "$0")/../.."   # experiments/ (the scripts expect it as working directory)
L=stageA/logs/mech
lane() {
  gpu=$1
  while true; do
    n=$(flock $L/next.txt bash -c "n=\$(cat $L/next.txt); echo \$((n+1)) > $L/next.txt; echo \$n")
    job=$(sed -n "$((n+1))p" $L/queue.txt)
    [ -z "$job" ] && break
    CUDA_VISIBLE_DEVICES=$gpu env -u LD_LIBRARY_PATH ../.venv/bin/python -u scripts/theory/exp_mechanism.py $job > $L/$job.log 2>&1
    echo "$(date '+%m-%d %T') gpu$gpu done $job (exit $?)" >> $L/progress.txt
  done
}
for g in 6 7; do for i in 1 2 3 4; do lane $g & sleep 5; done; done
wait
echo "$(date '+%m-%d %T') MECH_DONE" >> $L/progress.txt
