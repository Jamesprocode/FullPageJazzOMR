#!/bin/bash
# Runs on the Lambda machine. When the run reaches the final stage (9): restart it from the stage-8 checkpoint
# with 1 page per GPU (effective batch 4) and no early stop, so it keeps training until someone stops it.
cd ~/work; L=logs/fullclean_v2.log; S=logs/stage9_switch.log
echo "$(date -u +%T) waiting for stage 9" >> $S
until grep -q "Best-val/ser checkpoint now active" $L; do sleep 20; done
echo "$(date -u +%T) stage 9 reached" >> $S
sleep 8
tmux kill-session -t "=wd_fullclean_v2" 2>/dev/null
tmux send-keys -t "=fullclean_v2:" C-c 2>/dev/null
for i in $(seq 1 15); do tmux has-session -t "=fullclean_v2" 2>/dev/null || break; sleep 2; done
tmux kill-session -t "=fullclean_v2" 2>/dev/null; sleep 3
pgrep -f "^/home/ubuntu/work/env/bin/python .*train.py" | xargs -r kill -9 2>/dev/null; sleep 3
if [ ! -f runs/fullclean_v2/pagecrop_fold0_stage8.ckpt ]; then echo "$(date -u +%T) no stage-8 checkpoint; not restarting" >> $S; exit 1; fi
cp runs/fullclean_v2/pagecrop_fold0_stage8.ckpt runs/fullclean_v2/resume_stage9.ckpt
echo "$(date -u +%T) restarted at stage 9: 1 page per GPU (effective batch 4), no early stop" | tee -a $S >> $L
tmux new-session -d -s fullclean_v2 "cd ~/work/FullPageJazzOMR_ddp2 && export CUDA_VISIBLE_DEVICES=0,1,2,3 WANDB_MODE=offline PYTHONUNBUFFERED=1 && ~/work/env/bin/python train.py --config config/fullclean_v2_s9.gin --resume $HOME/work/runs/fullclean_v2/resume_stage9.ckpt --resume_stage 9 --batch_size 1 2>&1 | tee -a $HOME/work/$L; echo EXIT_CODE=\${PIPESTATUS[0]} >> $HOME/work/$L"
sleep 120
d=$(ls -dt FullPageJazzOMR_ddp2/logs/wandb/offline-run-* | head -1)
tmux kill-session -t "=wsync_fullclean_v2" 2>/dev/null
tmux new-session -d -s wsync_fullclean_v2 "cd ~/work && ~/work/wandb_env/bin/wandb beta sync --live $d 2>&1 | tee logs/wsync/wsync_fullclean_v2_s9.log"
echo "$(date -u +%T) live upload restarted for $d" >> $S
