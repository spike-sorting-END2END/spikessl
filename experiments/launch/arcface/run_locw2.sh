#!/bin/bash
cd "$(dirname "$0")/../.."   # experiments/ (the scripts expect it as working directory)
while pgrep -f "scripts/ibl/loc_weight_test.py" > /dev/null; do sleep 30; done
env -u LD_LIBRARY_PATH CUDA_VISIBLE_DEVICES= ../.venv/bin/python scripts/ibl/loc_weight_test.py vicreg_weak_nocoords_s0 vicreg_weak_nocoords_s1 vicreg_weak_nocoords_s2 >> stageA/logs/loc_weight_test.log 2>&1
echo LOCW2_DONE >> stageA/logs/loc_weight_test.log
