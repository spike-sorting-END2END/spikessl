#!/bin/bash
# Fill-in jobs after experiment II (docs/notes/2026-11-22_plan.md): HOU fine-tune ((c) I optional), B3 on
# sim_train16 (U2), B2 exact-step cells (B2x), exp2 per-mouse evaluation, ARI re-evaluation of the scaling runs.
# Dynamic queue, 3 lanes per GPU on GPUs 6 and 7; queue.txt lines "<log name>|<script and args>".
cd "$(dirname "$0")/../.."   # experiments/ (the scripts expect it as working directory)
L=stageA/logs/fill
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
for sp in rand depth; do
  CUDA_VISIBLE_DEVICES=6 env -u LD_LIBRARY_PATH ../.venv/bin/python -u scripts/ibl/hou_eval.py $sp \
    $(for i in ftsim ftM2; do for s in 0 1 2; do printf "hou_${sp}_${i}_s$s "; done; done) > $L/hou_eval_$sp.log 2>&1
  echo "$(date '+%m-%d %T') hou_eval $sp (exit $?)" >> $L/progress.txt
done
echo "$(date '+%m-%d %T') FILL_DONE" >> $L/progress.txt
