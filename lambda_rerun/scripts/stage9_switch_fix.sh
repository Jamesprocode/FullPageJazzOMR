#!/bin/bash
# usage: stage9_switch_fix.sh <run> <code_dir>
# When <run> reaches the final stage: restart it from its stage-8 checkpoint with config/<run>_s9.gin
# (1 page per GPU, learning rate halved with the batch, no early stop except the 25% rule).
RUN=$1; CODE=$2; cd ~/work; L=logs/$RUN.log; S=logs/stage9_switch_$RUN.log
echo "$(date -u +%T) waiting for stage 9" >> $S
until grep -q "Best-val/ser checkpoint now active" $L 2>/dev/null; do sleep 20; done
echo "$(date -u +%T) stage 9 reached" >> $S; sleep 8
if [ ! -f runs/$RUN/pagecrop_fold0_stage8.ckpt ]; then echo "$(date -u +%T) no stage-8 checkpoint; run left as it is" >> $S; exit 1; fi
tmux kill-session -t "=wd_$RUN" 2>/dev/null
tmux send-keys -t "=$RUN:" C-c 2>/dev/null
for i in $(seq 1 15); do tmux has-session -t "=$RUN" 2>/dev/null || break; sleep 2; done
tmux kill-session -t "=$RUN" 2>/dev/null; sleep 3
pgrep -f "^/home/ubuntu/work/env/bin/python .*train.py --config config/$RUN" | xargs -r kill -9 2>/dev/null; sleep 3
cp runs/$RUN/pagecrop_fold0_stage8.ckpt runs/$RUN/resume_stage9.ckpt
tmux new-session -d -s $RUN "cd ~/work/$CODE && export CUDA_VISIBLE_DEVICES=0,1,2,3 WANDB_MODE=offline PYTHONUNBUFFERED=1 && ~/work/env/bin/python train.py --config config/${RUN}_s9.gin --resume $HOME/work/runs/$RUN/resume_stage9.ckpt --resume_stage 9 --batch_size 1 2>&1 | tee -a $HOME/work/$L; echo EXIT_CODE=\${PIPESTATUS[0]} >> $HOME/work/$L"
echo "$(date -u +%T) restarted at stage 9: 1 page per GPU (effective batch 4), learning rate from config/${RUN}_s9.gin, no early stop" | tee -a $S >> $L
sleep 120
d=$(ls -dt $CODE/logs/wandb/offline-run-* | head -1)
tmux kill-session -t "=wsync_$RUN" 2>/dev/null
tmux new-session -d -s wsync_$RUN "cd ~/work && ~/work/wandb_env/bin/wandb beta sync --live $d 2>&1 | tee logs/wsync/wsync_${RUN}_s9.log"
echo "$(date -u +%T) live upload restarted for $d" >> $S
