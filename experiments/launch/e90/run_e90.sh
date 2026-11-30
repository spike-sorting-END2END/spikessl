#!/bin/bash
# 90-epoch versions of the 8 main objectives (3 seeds), 3 lanes per GPU on GPUs 4 and 7; then evaluation.
cd "$(dirname "$0")/../.."   # experiments/ (the scripts expect it as working directory)
L=stageA/logs/e90
export OPENBLAS_NUM_THREADS=8
echo "$(date +%T) start" >> $L/progress.txt
JOBS=()
for s in 0 1 2; do
  JOBS+=("$s vicreg cmp6weake90 --aug-weak" "$s vicreg cmp6e90" "$s lejepa cmp6e90" "$s dino cmp6e90"
         "$s simclr cmp6e90" "$s simclr cmp6tau05e90 --tau 0.5" "$s mocov3 cmp6e90" "$s dcl cmp6e90")
done
lane(){ local gpu=$1 k=$2 i=0
  for j in "${JOBS[@]}"; do
    if (( i % 6 == k )); then
      set -- $j; s=$1; m=$2; tag=$3; shift 3
      CUDA_VISIBLE_DEVICES=$gpu env -u LD_LIBRARY_PATH ../.venv/bin/python -u stage_a.py --method $m --origins com \
        --seeds $s --epochs 90 --tag $tag "$@" > "$L/${m}_${tag}_s${s}.log" 2>&1
      echo "$(date +%T) done $m $tag s$s (exit $?)" >> $L/progress.txt
    fi; i=$((i+1)); done; }
for k in 0 1 2; do lane 4 $k & done
for k in 3 4 5; do lane 7 $k & done
wait
echo "$(date +%T) TRAIN_DONE" >> $L/progress.txt
CUDA_VISIBLE_DEVICES=4 env -u LD_LIBRARY_PATH ../.venv/bin/python -u scripts/exp_fair_eval.py > $L/fair_eval.log 2>&1
echo "$(date +%T) FAIR_DONE (exit $?)" >> $L/progress.txt
CUDA_VISIBLE_DEVICES=4 env -u LD_LIBRARY_PATH ../.venv/bin/python -u scripts/precision_recall.py sim > $L/precision_recall.log 2>&1
echo "$(date +%T) E90_DONE (exit $?)" >> $L/progress.txt
