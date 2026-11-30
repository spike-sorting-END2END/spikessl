#!/bin/bash
# E3 dynamic queue: 4 lanes on each of GPUs 6 and 7; lanes pop queue.txt lines (flock on next.txt).
# Jobs other than d0 wait until the E2 build has finished (BUILD_DONE).
cd "$(dirname "$0")/../.."   # experiments/ (the scripts expect it as working directory)
L=stageA/logs/chronic_e3
lane() {
  gpu=$1
  while true; do
    n=$(flock $L/next.txt bash -c "n=\$(cat $L/next.txt); echo \$((n+1)) > $L/next.txt; echo \$n")
    job=$(sed -n "$((n+1))p" $L/queue.txt)
    [ -z "$job" ] && break
    case "$job" in d0*) ;; *) until grep -q BUILD_DONE stageA/logs/chronic/progress.txt; do sleep 60; done ;; esac
    name=$(echo $job | tr ' ' '_')
    CUDA_VISIBLE_DEVICES=$gpu env -u LD_LIBRARY_PATH ../.venv/bin/python -u scripts/chronic/exp_chronic.py $job > $L/$name.log 2>&1
    echo "$(date '+%m-%d %T') gpu$gpu done $job (exit $?)" >> $L/progress.txt
  done
}
for g in 6 7; do for i in 1 2 3 4; do lane $g & sleep 5; done; done
wait
echo "$(date '+%m-%d %T') E3_DONE" >> $L/progress.txt
