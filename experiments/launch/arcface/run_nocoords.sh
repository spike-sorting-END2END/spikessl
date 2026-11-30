#!/bin/bash
cd "$(dirname "$0")/../.."   # experiments/ (the scripts expect it as working directory)
PY="../.venv/bin/python"
run() { env -u LD_LIBRARY_PATH CUDA_VISIBLE_DEVICES=$1 $PY scripts/ibl/train_ibl.py vicreg weak $2 --no-coords > stageA/logs/arcface/train_nocoords_s$2.log 2>&1; }
run 1 0 & run 2 1 & wait
run 1 2
echo TRAIN_DONE
env -u LD_LIBRARY_PATH CUDA_VISIBLE_DEVICES=1 $PY scripts/ibl/eval_ibl.py vicreg_weak_nocoords_s0 vicreg_weak_nocoords_s1 vicreg_weak_nocoords_s2 > stageA/logs/arcface/eval_ibl_nocoords.log 2>&1
echo EVAL_DONE
