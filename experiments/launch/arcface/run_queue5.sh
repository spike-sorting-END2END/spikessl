# Joint SupCon (sim, P x K) + VICReg (IBL session_00), 3 seeds, then open-set + IBL evaluation.
cd "$(dirname "$0")/../.."   # experiments/ (the scripts expect it as working directory)
L=stageA/logs/arcface; PY=../.venv/bin/python
echo "$(date +%H:%M:%S) start" > $L/progress5.txt
tr() { env -u LD_LIBRARY_PATH CUDA_VISIBLE_DEVICES=$1 $PY scripts/arcface/train_joint.py $2 --sup supcon > $L/train5_joint_supcon_s$2.log 2>&1
       echo "$(date +%H:%M:%S) done joint-supcon s$2 (exit $?)" >> $L/progress5.txt; }
tr 1 0 & tr 2 1 & tr 1 2 & wait
echo "$(date +%H:%M:%S) TRAIN DONE" >> $L/progress5.txt
env -u LD_LIBRARY_PATH CUDA_VISIBLE_DEVICES=1 $PY scripts/arcface/eval_open_set.py > $L/eval_sim5.log 2>&1 &
# IBL evaluation (scripts/ibl/eval_ibl.py appends one entry per run to stageA/analysis/ibl_eval.json)
env -u LD_LIBRARY_PATH CUDA_VISIBLE_DEVICES=2 PYTHONUNBUFFERED=1 $PY scripts/ibl/eval_ibl.py joint_supcon_l1_s0 joint_supcon_l1_s1 joint_supcon_l1_s2 > $L/eval_ibl5.log 2>&1
wait
echo "$(date +%H:%M:%S) EVAL DONE" >> $L/progress5.txt
