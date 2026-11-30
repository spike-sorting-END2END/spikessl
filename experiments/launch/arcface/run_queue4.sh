#!/bin/bash
# Five supervised objectives (docs/notes/supervised_objectives.md), 3 seeds, sim_train only;
# 4 streams on GPUs 1 and 2 (shared with another job), then simulated open-set + zero-shot IBL evaluation.
cd "$(dirname "$0")/../.."   # experiments/ (the scripts expect it as working directory)
PY="../.venv/bin/python"; L=stageA/logs/arcface; P=$L/progress4.txt
run() { local gpu=$1; shift; local tag=$(echo "$@" | tr ' ' '_')
        env -u LD_LIBRARY_PATH CUDA_VISIBLE_DEVICES=$gpu $PY -u scripts/arcface/train_open_set.py "$@" > $L/train4_$tag.log 2>&1
        echo "$(date +%H:%M:%S) done $tag (exit $?)" >> $P; }
echo "$(date +%H:%M:%S) start" > $P
( run 1 arcface 0 --center 10; run 1 supcon 0;    run 1 fpr 0;        run 1 fpr-sphere 1 ) &
( run 1 supvicreg 0;           run 1 fpr-sphere 0; run 1 arcface 1 --center 10; run 1 supcon 2 ) &
( run 2 supcon 1;              run 2 fpr 1;        run 2 supvicreg 2;  run 2 fpr-sphere 2 ) &
( run 2 supvicreg 1;           run 2 arcface 2 --center 10; run 2 fpr 2 ) &
wait
echo "$(date +%H:%M:%S) TRAIN DONE" >> $P
for s in 0 1 2; do
  for pair in "simarcfacec10:arcface_s${s}_c10" "simsupcon:supcon_s$s" "simsupvicreg:supvicreg_s$s" "simfpr:fpr_s$s" "simfprsphere:fpr-sphere_s$s"; do
    n=${pair%%:*}; d=${pair#*:}; mkdir -p stageA/ibl_runs/${n}_s$s
    ln -sf ../../arcface_runs/$d/encoder.pt stageA/ibl_runs/${n}_s$s/encoder.pt
  done
done
env -u LD_LIBRARY_PATH CUDA_VISIBLE_DEVICES=1 $PY scripts/arcface/eval_open_set.py > $L/eval_sim4.log 2>&1
echo "$(date +%H:%M:%S) EVAL SIM DONE (exit $?)" >> $P
env -u LD_LIBRARY_PATH CUDA_VISIBLE_DEVICES=1 $PY scripts/ibl/eval_ibl.py \
  $(for n in simarcfacec10 simsupcon simsupvicreg simfpr simfprsphere; do echo ${n}_s0 ${n}_s1 ${n}_s2; done) > $L/eval_ibl4.log 2>&1
echo "$(date +%H:%M:%S) EVAL IBL DONE (exit $?)" >> $P
