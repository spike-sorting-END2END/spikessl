#!/bin/bash
# Calibration windows that start at the drift onset (60 s): [60, 90) and [60, 120), pretrained, 366 steps, 3 seeds.
cd "$(dirname "$0")/../.."   # experiments/ (the scripts expect it as working directory)
L=stageA/logs/calib_from60
for s in 0 1 2; do
  ( CUDA_VISIBLE_DEVICES=$(( 6 + s % 2 )) env -u LD_LIBRARY_PATH OPENBLAS_NUM_THREADS=8 ../.venv/bin/python scripts/exp_calibration.py run 90 pre 366 $s 60 > $L/t90_s$s.log 2>&1
    CUDA_VISIBLE_DEVICES=$(( 6 + s % 2 )) env -u LD_LIBRARY_PATH OPENBLAS_NUM_THREADS=8 ../.venv/bin/python scripts/exp_calibration.py run 120 pre 366 $s 60 > $L/t120_s$s.log 2>&1 ) &
done
wait
echo DONE > $L/done.txt
