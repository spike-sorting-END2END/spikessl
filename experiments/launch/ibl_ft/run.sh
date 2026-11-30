#!/bin/bash
# queue of IBL fine-tuning runs; 3 workers on GPU 6 and 3 on GPU 7
cd "$(dirname "$0")/../.."   # experiments/ (the scripts expect it as working directory)
i=0
while read a e s; do
  g=$([ $((i % 2)) -eq 0 ] && echo 6 || echo 7); i=$((i+1))
  echo "$g $a $e $s"
done < stageA/logs/ibl_ft/jobs.txt | xargs -P 6 -L 1 bash -c 'CUDA_VISIBLE_DEVICES=$0 env -u LD_LIBRARY_PATH ../.venv/bin/python scripts/ibl/finetune_from_sim.py train $1 $2 $3 > stageA/logs/ibl_ft/$1_e$2_s$3.log 2>&1'
echo ALL_TRAIN_DONE
