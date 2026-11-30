#!/bin/bash
# 270-epoch runs for LeJEPA, DINO, SimCLR tau 0.1 / 0.5 (as stageA/logs/curves/run.sh: warm-up 2, 3 seeds),
# 6 lanes on GPUs 6 and 7, then exp_fair_eval (adds only the new keys).
cd "$(dirname "$0")/../.."   # experiments/ (the scripts expect it as working directory)
L=stageA/logs/curves_e270
export OPENBLAS_NUM_THREADS=8
echo "$(date +%T) start" >> $L/progress.txt
JOBS=()
for s in 0 1 2; do
  JOBS+=("$s lejepa cmp6e270" "$s dino cmp6e270" "$s simclr cmp6e270" "$s simclr cmp6tau05e270 --tau 0.5")
done
lane(){ local gpu=$1 k=$2 i=0
  for j in "${JOBS[@]}"; do
    if (( i % 6 == k )); then
      set -- $j; s=$1; m=$2; tag=$3; shift 3
      CUDA_VISIBLE_DEVICES=$gpu env -u LD_LIBRARY_PATH ../.venv/bin/python -u stage_a.py --method $m --origins com \
        --seeds $s --epochs 270 --warmup-epochs 2 --tag $tag "$@" > "$L/${m}_${tag}_s${s}.log" 2>&1
      echo "$(date +%T) done $m $tag s$s (exit $?)" >> $L/progress.txt
    fi; i=$((i+1)); done; }
for k in 0 1 2; do lane 6 $k & done
for k in 3 4 5; do lane 7 $k & done
wait
echo "$(date +%T) TRAIN_DONE" >> $L/progress.txt
CUDA_VISIBLE_DEVICES=6 env -u LD_LIBRARY_PATH ../.venv/bin/python -u scripts/exp_fair_eval.py > $L/fair_eval.log 2>&1
echo "$(date +%T) ALL_DONE (exit $?)" >> $L/progress.txt
