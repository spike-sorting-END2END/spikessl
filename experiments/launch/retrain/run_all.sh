#!/bin/bash
# Retrain all methods on the fixed cache (local peak search). 4 streams: 2 on GPU 1, 2 on GPU 2.
cd "$(dirname "$0")/../.."   # experiments/ (the scripts expect it as working directory)
jobs=()
for s in 0 1 2 3 4; do for m in vicreg lejepa dino-sk dino simclr dcl dinov2; do jobs+=("$m $s cmp6"); done; jobs+=("vicreg $s cmp6weak"); done
stream() {   # $1 = gpu, $2 = stream index (0..3)
  local i=0
  for j in "${jobs[@]}"; do
    if [ $((i % 4)) -eq $2 ]; then
      set -- $1 $2 $j
      local extra=""; [ "$5" = "cmp6weak" ] && extra="--aug-weak"
      CUDA_VISIBLE_DEVICES=$1 env -u LD_LIBRARY_PATH ../.venv/bin/python stage_a.py --method $3 --origins com --seeds $4 \
        --tag $5 --workers 4 $extra > stageA/logs/retrain/${3}_s${4}_${5}.log 2>&1
      echo "$(date +%T) done $3 s$4 $5 (exit $?)" >> stageA/logs/retrain/progress.txt
    fi
    i=$((i + 1))
  done
}
stream 1 0 & stream 1 1 & stream 2 2 & stream 2 3 &
wait
echo "$(date +%T) ALL DONE" >> stageA/logs/retrain/progress.txt
