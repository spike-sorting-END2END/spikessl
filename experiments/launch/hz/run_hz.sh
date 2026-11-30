#!/bin/bash
# Where the loss terms act: VICReg and LeJEPA (SIGReg), default augmentations, 30 epochs, 3 seeds.
#   noproj: no projector (invariance and anti-collapse term on h); regh: anti-collapse on h, invariance on z;
#   invh: invariance on h, anti-collapse on z.  (z/z = the existing cmp6 runs.)
# 3 lanes on GPUs 4 and 7; evaluation after the NAT evaluations (run_nat_sup.sh) have finished.
cd "$(dirname "$0")/../.."   # experiments/ (the scripts expect it as working directory)
L=stageA/logs/hz
export OPENBLAS_NUM_THREADS=8
echo "$(date +%T) start" >> $L/progress.txt
JOBS=()
for s in 0 1 2; do
  for m in vicreg lejepa; do
    JOBS+=("$s $m cmp6noproj --no-projector" "$s $m cmp6regh --reg-on emb" "$s $m cmp6invh --inv-on emb")
  done
done
lane(){ local gpu=$1 k=$2 i=0
  for j in "${JOBS[@]}"; do
    if (( i % 6 == k )); then
      set -- $j; s=$1; m=$2; tag=$3; shift 3
      CUDA_VISIBLE_DEVICES=$gpu env -u LD_LIBRARY_PATH ../.venv/bin/python -u stage_a.py --method $m --origins com \
        --seeds $s --epochs 30 --tag $tag "$@" > "$L/${m}_${tag}_s${s}.log" 2>&1
      echo "$(date +%T) done $m $tag s$s (exit $?)" >> $L/progress.txt
    fi; i=$((i+1)); done; }
for k in 0 1 2; do lane 4 $k & done
for k in 3 4 5; do lane 7 $k & done
wait
echo "$(date +%T) TRAIN_DONE" >> $L/progress.txt
until grep -q SUP_DONE stageA/logs/nat/progress_sup.txt; do sleep 60; done
CUDA_VISIBLE_DEVICES=4 env -u LD_LIBRARY_PATH ../.venv/bin/python -u scripts/exp_fair_eval.py > $L/fair_eval.log 2>&1
echo "$(date +%T) FAIR_DONE (exit $?)" >> $L/progress.txt
CUDA_VISIBLE_DEVICES=4 env -u LD_LIBRARY_PATH ../.venv/bin/python -u scripts/loc_fixed_scale.py > $L/loc_fixed_scale.log 2>&1
echo "$(date +%T) LOC_DONE (exit $?)" >> $L/progress.txt
CUDA_VISIBLE_DEVICES=7 env -u LD_LIBRARY_PATH ../.venv/bin/python -u scripts/exp_linear_probe.py > $L/linear_probe.log 2>&1
echo "$(date +%T) HZ_DONE (exit $?)" >> $L/progress.txt
