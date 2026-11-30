#!/bin/bash
# IBL round 1: VICReg default / weak, LocaLeJEPA-K4 weak, SimCLR (tau 0.1) default; seeds 0-2; 4 streams on GPUs 1, 2.
cd "$(dirname "$0")/../.."   # experiments/ (the scripts expect it as working directory)
L=stageA/logs/ibl
jobs=()
for s in 0 1 2; do jobs+=("vicreg weak $s" "localejepa weak $s" "vicreg default $s" "simclr default $s"); done
stream() {  # gpu, job indices
  g=$1; shift
  for k in "$@"; do set -- ${jobs[$k]}
    env -u LD_LIBRARY_PATH CUDA_VISIBLE_DEVICES=$g ../.venv/bin/python scripts/ibl/train_ibl.py $1 $2 $3 > $L/train_${1}_${2}_s${3}.log 2>&1
    echo "$(date +%T) done $1 $2 s$3 (exit $?)"
  done
}
stream 1 0 4 8 & stream 2 1 5 9 & stream 1 2 6 10 & stream 2 3 7 11 &
wait
echo "IBL TRAIN1 DONE"
env -u LD_LIBRARY_PATH CUDA_VISIBLE_DEVICES=1 ../.venv/bin/python scripts/ibl/eval_ibl.py > $L/eval1.log 2>&1
echo "IBL EVAL1 DONE (exit $?)"
