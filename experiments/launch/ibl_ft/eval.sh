#!/bin/bash
cd "$(dirname "$0")/../.."   # experiments/ (the scripts expect it as working directory)
i=0
while read line; do
  g=$([ $((i % 2)) -eq 0 ] && echo 6 || echo 7)
  CUDA_VISIBLE_DEVICES=$g env -u LD_LIBRARY_PATH ../.venv/bin/python scripts/ibl/finetune_from_sim.py eval $line > stageA/logs/ibl_ft/eval_$i.log 2>&1 &
  i=$((i+1))
done < stageA/logs/ibl_ft/eval_names.txt
wait
echo ALL_EVAL_DONE
