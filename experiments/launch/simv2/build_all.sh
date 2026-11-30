#!/bin/bash
cd "$(dirname "$0")/../.."   # experiments/ (the scripts expect it as working directory)
B="env -u LD_LIBRARY_PATH CUDA_VISIBLE_DEVICES= ../.venv/bin/python scripts/arcface/build_sim_train_v2.py"
($B 0 1 > stageA/logs/simv2/build_a.log 2>&1) &
($B 2 3 > stageA/logs/simv2/build_b.log 2>&1) &
($B 4 5 > stageA/logs/simv2/build_c.log 2>&1) &
($B 6 7 > stageA/logs/simv2/build_d.log 2>&1) &
wait
$B --index > stageA/logs/simv2/index.log 2>&1
env -u LD_LIBRARY_PATH ../.venv/bin/python scripts/ibl/sim_audit.py sim_train_v2 > stageA/logs/simv2/audit.log 2>&1
grep -a "^session" stageA/logs/simv2/build_?.log; grep -v libtinfo stageA/logs/simv2/index.log stageA/logs/simv2/audit.log
echo SIMV2_DONE
