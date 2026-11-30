#!/bin/bash
# Noise As Targets: 4 variants x 3 seeds, VICReg-LV augmentations (--aug-weak), 30 epochs; 3 lanes on GPUs 4 and 7;
# then fair evaluation, fixed-scale location and linear probe.
cd "$(dirname "$0")/../.."   # experiments/ (the scripts expect it as working directory)
L=stageA/logs/nat
export OPENBLAS_NUM_THREADS=8
echo "$(date +%T) start" >> $L/progress.txt
JOBS=()
for s in 0 1 2; do
  JOBS+=("$s natN 0" "$s nat1000 1000" "$s nat400 400" "$s nat100 100")
done
lane(){ local gpu=$1 k=$2 i=0
  for j in "${JOBS[@]}"; do
    if (( i % 6 == k )); then
      set -- $j; s=$1; tag=$2; nt=$3
      CUDA_VISIBLE_DEVICES=$gpu env -u LD_LIBRARY_PATH ../.venv/bin/python -u stage_a.py --method nat --origins com \
        --seeds $s --epochs 30 --aug-weak --nat-targets $nt --tag $tag > "$L/${tag}_s${s}.log" 2>&1
      echo "$(date +%T) done $tag s$s (exit $?)" >> $L/progress.txt
    fi; i=$((i+1)); done; }
for k in 0 1 2; do lane 4 $k & done
for k in 3 4 5; do lane 7 $k & done
wait
echo "$(date +%T) TRAIN_DONE" >> $L/progress.txt
CUDA_VISIBLE_DEVICES=4 env -u LD_LIBRARY_PATH ../.venv/bin/python -u scripts/exp_fair_eval.py > $L/fair_eval.log 2>&1
echo "$(date +%T) FAIR_DONE (exit $?)" >> $L/progress.txt
CUDA_VISIBLE_DEVICES=4 env -u LD_LIBRARY_PATH ../.venv/bin/python -u scripts/loc_fixed_scale.py > $L/loc_fixed_scale.log 2>&1
echo "$(date +%T) LOC_DONE (exit $?)" >> $L/progress.txt
CUDA_VISIBLE_DEVICES=7 env -u LD_LIBRARY_PATH ../.venv/bin/python -u scripts/exp_linear_probe.py > $L/linear_probe.log 2>&1
echo "$(date +%T) NAT_DONE (exit $?)" >> $L/progress.txt
