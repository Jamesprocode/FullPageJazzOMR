#!/bin/bash
# Train the staff model for the single-copy split (v3) once the main run has switched to stage 9 (GPU memory is
# lower then), and score the baseline with it on the v3 test pages.
cd ~/work; S=logs/v3_staff.log
until grep -q "restarted at stage 9" logs/fullclean_v2.log; do sleep 30; done
sleep 240
echo "$(date -u +%T) starting staff_v3" >> $S
tmux new-session -d -s staff_v3 "cd ~/work/ISMIR-Jazzmus_v3 && export CUDA_VISIBLE_DEVICES=2 WANDB_MODE=offline PYTHONUNBUFFERED=1 && ~/work/env/bin/python train.py --fold 0 --config config/replication/pretrained_syn_medium_v3.gin --model_type smt --batch_size 64 --accumulate_grad_batches 1 --lr 5e-4 --epochs 100 --patience 10 2>&1 | tee ~/work/logs/staff_v3.log; echo EXIT_CODE=\${PIPESTATUS[0]} >> ~/work/logs/staff_v3.log"
until grep -q "EXIT_CODE" logs/staff_v3.log 2>/dev/null; do sleep 30; done
if ! grep -q "EXIT_CODE=0" logs/staff_v3.log; then echo "$(date -u +%T) staff_v3 failed" >> $S; exit 1; fi
cp ISMIR-Jazzmus_v3/weights/smt/smt_0.ckpt weights/staff_v3.ckpt
echo "$(date -u +%T) staff_v3 done" >> $S
DATA_ROOT=$HOME/work/Jazzmuss_Data_v3 ./eval_dump.sh v3_base_test 2 $HOME/work/weights/staff_v3.ckpt "{}" test >> $S
until grep -q -E "EXIT_CODE|Traceback" logs/ed_v3_base_test.log 2>/dev/null; do sleep 20; done
DATA_ROOT=$HOME/work/Jazzmuss_Data_v3 ./eval_dump.sh v3_base_val 2 $HOME/work/weights/staff_v3.ckpt "{}" val >> $S
echo "$(date -u +%T) v3 baseline scoring started/finished" >> $S
