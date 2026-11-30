#!/bin/bash
# After run_after.sh: model-size (M) and compute (C) scaling, then the cost benchmark on an idle GPU.
cd "$(dirname "$0")/../.."   # experiments/ (the scripts expect it as working directory)
L=stageA/logs/scaling
export OPENBLAS_NUM_THREADS=16
until grep -q AFTER_DONE $L/progress.txt; do sleep 60; done
echo "$(date +%T) start M/C" >> $L/progress.txt
JOBS=()
for s in 0 1 2; do
  for m in vicreg simclr; do for d in 64 128 256; do [ $m = vicreg ] && [ $d = 128 ] && continue; JOBS+=("M $d $s $m"); done; done
  for m in vicreg simclr; do for e in 10 90; do JOBS+=("C $e $s $m"); done; done
  JOBS+=("M 128 $s vicreg" "C 30 $s vicreg")
done
lane(){ local gpu=$1 k=$2 i=0
  for j in "${JOBS[@]}"; do
    if (( i % 6 == k )); then
      CUDA_VISIBLE_DEVICES=$gpu env -u LD_LIBRARY_PATH ../.venv/bin/python -u scripts/exp_data_scaling.py $j > "$L/${j// /_}.log" 2>&1
      echo "$(date +%T) done $j (exit $?)" >> $L/progress.txt
    fi; i=$((i+1)); done; }
for k in 0 1 2; do lane 6 $k & done
for k in 3 4 5; do lane 7 $k & done
wait
for s in 0 1 2; do   # = M simclr d128 (same run): evaluated only after it has been trained
  CUDA_VISIBLE_DEVICES=6 env -u LD_LIBRARY_PATH ../.venv/bin/python -u scripts/exp_data_scaling.py C 30 $s simclr > "$L/C_30_${s}_simclr.log" 2>&1
done
echo "$(date +%T) MC_DONE" >> $L/progress.txt
CUDA_VISIBLE_DEVICES=6 env -u LD_LIBRARY_PATH ../.venv/bin/python -u scripts/benchmark_cost.py > $L/benchmark.log 2>&1
echo "$(date +%T) BENCH_DONE (exit $?)" >> $L/progress.txt
