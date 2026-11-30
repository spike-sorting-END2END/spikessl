#!/bin/bash
# E2: build the chronic simulation (36 recordings), 4 in parallel (CPU only), then the per-series index.
cd "$(dirname "$0")/../.."   # experiments/ (the scripts expect it as working directory)
L=stageA/logs/chronic
for s in h005 h05 hard jump; do env -u LD_LIBRARY_PATH ../.venv/bin/python scripts/chronic/build_chronic_sim.py build $s 0 >> $L/build_link.log 2>&1; done
for k in 1 2 3 4 5 6 7; do for s in h02 h005 h05 hard jump; do echo "$s $k"; done; done | \
  xargs -P 4 -L 1 bash -c 'env -u LD_LIBRARY_PATH ../.venv/bin/python -u scripts/chronic/build_chronic_sim.py build $0 $1 > '$L'/build_$0_$1.log 2>&1; echo "$(date "+%m-%d %T") done $0 $1 (exit $?)" >> '$L'/progress.txt'
for s in h02 h005 h05 hard jump; do env -u LD_LIBRARY_PATH ../.venv/bin/python scripts/chronic/build_chronic_sim.py index $s >> $L/index.log 2>&1; done
echo "$(date '+%m-%d %T') BUILD_DONE" >> $L/progress.txt
