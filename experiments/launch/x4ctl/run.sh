#!/bin/bash
cd "$(dirname "$0")/../.."   # experiments/ (the scripts expect it as working directory)
run(){ gpu=$1; shift; for j in "$@"; do CUDA_VISIBLE_DEVICES=$gpu env -u LD_LIBRARY_PATH ../.venv/bin/python scripts/theory/exp_mechanism.py $j > stageA/logs/x4ctl/$j.log 2>&1; echo "$j exit $?" >> stageA/logs/x4ctl/status; done; }
run 6 x4_fullsub_K256_s0 x4_fullsub_K1024_s0 x4_fullsub_K16_s0 x4_fullsub_K64_s0 &
run 7 x4_fullsub_K256_s1 x4_fullsub_K1024_s1 x4_fullsub_K16_s1 x4_fullsub_K64_s1 &
wait; echo FINISHED >> stageA/logs/x4ctl/status
