#!/bin/bash
# Queue: wait for the encoder retraining to finish, then
#   (a) fair evaluation of the retrained encoders (GPU 1, light) and
#   (b) CEED x5 and HuiduRep x5 retrained on our simulation (4 streams on GPUs 1 and 2),
#   (c) fair evaluation again, to add the retrained external representations.
cd "$(dirname "$0")/../.."   # experiments/ (the scripts expect it as working directory)
L=stageA/logs/retrain
until grep -q "ALL DONE" $L/progress.txt 2>/dev/null; do sleep 60; done
echo "$(date +%T) retrain finished, starting evaluation + external training" >> $L/progress.txt

CUDA_VISIBLE_DEVICES=1 env -u LD_LIBRARY_PATH ../.venv/bin/python scripts/exp_fair_eval.py > stageA/logs/loc/fair_retrained.log 2>&1 &
EVAL=$!

jobs=("ceed 0" "ceed 1" "ceed 2" "ceed 3" "ceed 4" "huidurep 0" "huidurep 1" "huidurep 2" "huidurep 3" "huidurep 4")
stream() {   # $1 gpu, $2 stream index
  local i=0
  for j in "${jobs[@]}"; do
    if [ $((i % 4)) -eq $2 ]; then
      set -- $1 $2 $j
      if [ "$3" = "ceed" ]; then
        CUDA_VISIBLE_DEVICES=$1 env -u LD_LIBRARY_PATH external/ceed-venv/bin/python scripts/baselines/train_ceed.py --seed $4 > $L/ceed_s$4.log 2>&1
      else
        CUDA_VISIBLE_DEVICES=$1 env -u LD_LIBRARY_PATH ../.venv/bin/python scripts/baselines/train_huidurep.py --seed $4 > $L/huidurep_s$4.log 2>&1
      fi
      echo "$(date +%T) done $3 s$4 (exit $?)" >> $L/progress.txt
    fi
    i=$((i + 1))
  done
}
stream 1 0 & stream 1 1 & stream 2 2 & stream 2 3 &
wait
echo "$(date +%T) EXTERNAL DONE" >> $L/progress.txt
CUDA_VISIBLE_DEVICES=1 env -u LD_LIBRARY_PATH ../.venv/bin/python scripts/exp_fair_eval.py > stageA/logs/loc/fair_with_external.log 2>&1
echo "$(date +%T) EVAL WITH EXTERNAL DONE" >> $L/progress.txt
