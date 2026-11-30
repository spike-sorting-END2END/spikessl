# Joint SupCon (sim, P x K) + VICReg (IBL session_00), 3 seeds, then open-set + IBL evaluation.
cd "$(dirname "$0")/../.."   # experiments/ (the scripts expect it as working directory)
L=stageA/logs/arcface; PY=../.venv/bin/python
echo "$(date +%H:%M:%S) start" > $L/progress5.txt
tr() { env -u LD_LIBRARY_PATH CUDA_VISIBLE_DEVICES=$1 $PY scripts/arcface/train_joint.py $2 --sup supcon > $L/train5_joint_supcon_s$2.log 2>&1
       echo "$(date +%H:%M:%S) done joint-supcon s$2 (exit $?)" >> $L/progress5.txt; }
tr 1 0 & tr 2 1 & tr 1 2 & wait
echo "$(date +%H:%M:%S) TRAIN DONE" >> $L/progress5.txt
env -u LD_LIBRARY_PATH CUDA_VISIBLE_DEVICES=1 $PY scripts/arcface/eval_open_set.py > $L/eval_sim5.log 2>&1 &
for s in 0 1 2; do
  env -u LD_LIBRARY_PATH CUDA_VISIBLE_DEVICES=$((1 + s % 2)) PYTHONUNBUFFERED=1 $PY /tmp/claude-1012/-data-lili-dongzeye-spike-sorting-END2END/9ee00133-24f1-4890-8dc4-4631e1886534/scratchpad/eval_ibl_part.py jointsupcon_s$s joint_supcon_l1_s$s > $L/eval_ibl5_s$s.log 2>&1 &
done
wait
echo "$(date +%H:%M:%S) EVAL DONE" >> $L/progress5.txt
