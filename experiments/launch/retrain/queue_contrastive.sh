#!/bin/bash
# Contrastive-learning ablations, after the encoder retraining:
#   MoCo v3 x5 seeds; SimCLR temperature 0.05 / 0.2 / 0.5 x3 seeds; SimCLR with GT-masked
#   (oracle) negatives x3 seeds. One stream per GPU (the external-model queue uses the GPUs too).
# Then: fair evaluation (serialised with the other evaluations by a file lock) and GMM + BIC.
cd "$(dirname "$0")/../.."   # experiments/ (the scripts expect it as working directory)
L=stageA/logs/retrain
until grep -q "ALL DONE" $L/progress.txt 2>/dev/null; do sleep 60; done
jobs=()
for s in 0 1 2 3 4; do jobs+=("mocov3 $s cmp6 0.1"); done
for s in 0 1 2; do for t in 0.05 0.2 0.5; do jobs+=("simclr $s cmp6tau${t/./} $t"); done; jobs+=("simclr-oracle $s cmp6 0.1"); done
stream() {   # $1 gpu, $2 stream index (0..1)
  local i=0
  for j in "${jobs[@]}"; do
    if [ $((i % 2)) -eq $2 ]; then
      set -- $1 $2 $j
      CUDA_VISIBLE_DEVICES=$1 env -u LD_LIBRARY_PATH ../.venv/bin/python stage_a.py --method $3 --origins com \
        --seeds $4 --tag $5 --tau $6 --workers 4 > $L/${3}_s${4}_${5}.log 2>&1
      echo "$(date +%T) done $3 s$4 $5 (exit $?)" >> $L/progress.txt
    fi
    i=$((i + 1))
  done
}
stream 1 0 & stream 2 1 &
wait
echo "$(date +%T) CONTRASTIVE DONE" >> $L/progress.txt
CUDA_VISIBLE_DEVICES=1 env -u LD_LIBRARY_PATH ../.venv/bin/python scripts/exp_fair_eval.py > stageA/logs/loc/fair_contrastive.log 2>&1
CUDA_VISIBLE_DEVICES=1 env -u LD_LIBRARY_PATH ../.venv/bin/python scripts/exp_gmm_bic.py > stageA/logs/loc/gmm_bic.log 2>&1
echo "$(date +%T) CONTRASTIVE EVAL DONE" >> $L/progress.txt
