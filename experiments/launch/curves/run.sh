#!/bin/bash
# plan 2026-11-22 (a): learning curves as separate runs. 3 and 10 epochs for 7 objectives, 270 epochs for VICReg
# and VICReg-LV; warm-up min(2, 0.2 x epochs); 3 seeds; 3 lanes per GPU on GPUs 6 and 7; then fair_eval.
cd "$(dirname "$0")/../.."   # experiments/ (the scripts expect it as working directory)
L=stageA/logs/curves
export OPENBLAS_NUM_THREADS=8
echo "$(date +%T) start" >> $L/progress.txt
JOBS=()
for s in 0 1 2; do                                   # longest first
  JOBS+=("$s 270 2 vicreg cmp6weake270 --aug-weak" "$s 270 2 vicreg cmp6e270")
done
for e in 10 3; do w=$(python3 -c "print(min(2, 0.2*$e))"); for s in 0 1 2; do
  JOBS+=("$s $e $w vicreg cmp6weake$e --aug-weak" "$s $e $w vicreg cmp6e$e" "$s $e $w lejepa cmp6e$e"
         "$s $e $w dino cmp6e$e" "$s $e $w simclr cmp6e$e" "$s $e $w simclr cmp6tau05e$e --tau 0.5"
         "$s $e $w mocov3 cmp6e$e")
done; done
lane(){ local gpu=$1 k=$2 i=0
  for j in "${JOBS[@]}"; do
    if (( i % 6 == k )); then
      set -- $j; s=$1; e=$2; w=$3; m=$4; tag=$5; shift 5
      CUDA_VISIBLE_DEVICES=$gpu env -u LD_LIBRARY_PATH ../.venv/bin/python -u stage_a.py --method $m --origins com \
        --seeds $s --epochs $e --warmup-epochs $w --tag $tag "$@" > "$L/${m}_${tag}_s${s}.log" 2>&1
      echo "$(date +%T) done $m $tag s$s (exit $?)" >> $L/progress.txt
    fi; i=$((i+1)); done; }
for k in 0 1 2; do lane 6 $k & done
for k in 3 4 5; do lane 7 $k & done
wait
echo "$(date +%T) TRAIN_DONE" >> $L/progress.txt
CUDA_VISIBLE_DEVICES=6 env -u LD_LIBRARY_PATH ../.venv/bin/python -u scripts/exp_fair_eval.py > $L/fair_eval.log 2>&1
echo "$(date +%T) CURVES_DONE (exit $?)" >> $L/progress.txt
