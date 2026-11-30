# A1 (joint, sim VICReg without labels) + A3 (joint, ArcFace on its own projector), 3 seeds each, then eval.
cd "$(dirname "$0")/../.."   # experiments/ (the scripts expect it as working directory)
L=stageA/logs/arcface; PY=../.venv/bin/python
echo "$(date +%H:%M:%S) start" > $L/progress8.txt
tr() { env -u LD_LIBRARY_PATH CUDA_VISIBLE_DEVICES=$1 $PY scripts/arcface/train_joint.py $3 --sup $2 > $L/train8_joint_$2_s$3.log 2>&1
       echo "$(date +%H:%M:%S) done joint-$2 s$3 (exit $?)" >> $L/progress8.txt; }
tr 1 vicreg 0 & tr 2 vicreg 1 & tr 1 vicreg 2 & tr 2 arcface-proj 0 & tr 1 arcface-proj 1 & tr 2 arcface-proj 2 & wait
echo "$(date +%H:%M:%S) TRAIN DONE" >> $L/progress8.txt
env -u LD_LIBRARY_PATH CUDA_VISIBLE_DEVICES=1 $PY scripts/arcface/eval_open_set.py > $L/eval_sim8.log 2>&1 &
i=0
for n in joint_vicreg_l1_s0 joint_vicreg_l1_s1 joint_vicreg_l1_s2 joint_arcproj_l1_s0 joint_arcproj_l1_s1 joint_arcproj_l1_s2; do
  env -u LD_LIBRARY_PATH CUDA_VISIBLE_DEVICES=$((1 + i % 2)) PYTHONUNBUFFERED=1 $PY /tmp/claude-1012/-data-lili-dongzeye-spike-sorting-END2END/9ee00133-24f1-4890-8dc4-4631e1886534/scratchpad/eval_ibl_part.py $n $n > $L/eval_ibl8_$n.log 2>&1 &
  i=$((i+1))
done
wait
echo "$(date +%H:%M:%S) EVAL DONE" >> $L/progress8.txt
