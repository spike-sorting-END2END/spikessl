#!/bin/bash
# Experiment II (scripts/ibl/exp2_pretrain_dist.py). Waits for the IBL fetch, the simulation variants and the
# cross-mouse test, then: IBL source caches S3-S6, 9 groups x 2 modes pools, and on GPUs 6 and 7 (3 lanes each,
# dynamic queue, 'all' mode first) per (group, mode, seed): pretrain -> eval 0 -> ft 1/3/10/30 + eval each.
cd "$(dirname "$0")/../.."   # experiments/ (the scripts expect it as working directory)
L=stageA/logs/exp2
PY="env -u LD_LIBRARY_PATH ../.venv/bin/python -u"
export OPENBLAS_NUM_THREADS=8
log(){ echo "$(date '+%m-%d %T') $*" >> $L/progress.txt; }
log "waiting for fetch / sim variants / cross-mouse"
until grep -q FETCH_DONE stageA/logs/ibl_pool/fetch.log 2>/dev/null && \
      [ $(ls stageA/sim_var_*/index.json 2>/dev/null | wc -l) -eq 4 ] && \
      grep -q XMOUSE_DONE stageA/logs/xmouse/progress.txt 2>/dev/null; do sleep 60; done
log "inputs ready"
for S in S3 S4 S5 S6; do
  P8=$(../.venv/bin/python -I -c "
import json, os
s = json.load(open('stageA/ibl_pool/selection.json'))
v = {'S3': s['S3_same_mice_other_days']['DY_009'] + s['S3_same_mice_other_days']['DY_016'],
     'S4': s['S4_same_mouse_same_day_other_probe'],
     'S5': [r['pid'] for r in s['S5_other_mice_same_site']], 'S6': [r['pid'] for r in s['S6_other_mice_other_site']]}['$S']
print(' '.join(p[:8] for p in v if os.path.exists(f'stageA/ibl_pool/raw/{p[:8]}.npz')))")
  [ -f stageA/ibl_pool/$S/index.json ] || $PY scripts/ibl/build_ibl_pool.py cache $S $P8 > $L/cache_$S.log 2>&1
  log "cache $S ($P8) exit $?"
done
for m in equal all; do for g in S1 S2 S3 S4 S5 S6 M1 M2 M3; do
  $PY scripts/ibl/exp2_pretrain_dist.py pool $g $m >> $L/pools.log 2>&1; log "pool $g $m exit $?"
done; done
JOBS=()
for m in all equal; do for s in 0 1 2; do for g in M3 M2 M1 S3 S6 S5 S2 S1 S4; do JOBS+=("$g $m $s"); done; done; done
printf '%s\n' "${JOBS[@]}" > $L/queue.txt; echo 0 > $L/next.txt
N=${#JOBS[@]}
lane(){ local gpu=$1
  while true; do
    i=$(flock $L/next.lock bash -c "i=\$(cat $L/next.txt); echo \$((i+1)) > $L/next.txt; echo \$i")
    (( i >= N )) && break
    set -- $(sed -n "$((i+1))p" $L/queue.txt); g=$1; m=$2; s=$3
    {
      CUDA_VISIBLE_DEVICES=$gpu $PY scripts/ibl/exp2_pretrain_dist.py pretrain $g $m $s
      CUDA_VISIBLE_DEVICES=$gpu $PY scripts/ibl/exp2_pretrain_dist.py eval $g $m $s 0
      for e in 1 3 10 30; do
        CUDA_VISIBLE_DEVICES=$gpu $PY scripts/ibl/exp2_pretrain_dist.py ft $g $m $s $e
        CUDA_VISIBLE_DEVICES=$gpu $PY scripts/ibl/exp2_pretrain_dist.py eval $g $m $s $e
      done
    } > "$L/${g}_${m}_s${s}.log" 2>&1
    log "done $g $m s$s (exit $?)"
  done; }
for k in 0 1 2; do lane 6 & done
for k in 0 1 2; do lane 7 & done
wait
../.venv/bin/python scripts/ibl/exp2_pretrain_dist.py summary > $L/summary.txt 2>&1
log "EXP2_DONE"
