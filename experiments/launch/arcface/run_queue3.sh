#!/bin/bash
# ArcFace on the projector output (z still clustered). Starts with queue2 (after the first queue's training).
cd "$(dirname "$0")/../.."   # experiments/ (the scripts expect it as working directory)
PY="../.venv/bin/python"; L=stageA/logs/arcface
until grep -q "TRAIN DONE" $L/progress.txt 2>/dev/null; do sleep 60; done
ap() { env -u LD_LIBRARY_PATH CUDA_VISIBLE_DEVICES=$1 $PY scripts/arcface/train_open_set.py arcface $2 --proj > $L/train_arcface_proj_s$2.log 2>&1
       echo "$(date +%H:%M:%S) done arcface-proj s$2 (exit $?)" >> $L/progress3.txt; }
( ap 1 0; ap 1 2 ) & ap 2 1 &
wait
until grep -q "EVAL SIM DONE" $L/progress2.txt 2>/dev/null; do sleep 60; done     # open_set_eval.json is shared
env -u LD_LIBRARY_PATH CUDA_VISIBLE_DEVICES=1 $PY scripts/arcface/eval_open_set.py > $L/eval_sim3.log 2>&1
echo "EVAL SIM DONE (exit $?)" >> $L/progress3.txt
for s in 0 1 2; do mkdir -p stageA/ibl_runs/simarcfaceproj_s$s
  ln -sf ../../arcface_runs/arcface_s${s}_proj/encoder.pt stageA/ibl_runs/simarcfaceproj_s$s/encoder.pt; done
env -u LD_LIBRARY_PATH CUDA_VISIBLE_DEVICES=1 $PY scripts/ibl/eval_ibl.py simarcfaceproj_s0 simarcfaceproj_s1 simarcfaceproj_s2 > $L/eval_ibl3.log 2>&1
echo "EVAL IBL DONE (exit $?)" >> $L/progress3.txt
