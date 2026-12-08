#!/bin/bash
# usage: overnight2.sh <tag>
# 1. At 11:00 UTC (6 AM EST): score the current run's best-on-validation final checkpoint on the test pages.
# 2. Then hand the four GPUs to the run on split <tag>, if its staff model is ready. The current run's checkpoints
#    are kept, so it can be resumed.
TAG=$1; RUN=fullclean_$TAG; cd ~/work; O=logs/overnight.log
t=$(date -u -d "today 11:00" +%s); now=$(date -u +%s); [ $t -gt $now ] && sleep $((t - now))
echo "$(date -u +%T) scoring the current run" >> $O
./final_eval.sh 1100utc 3 > /dev/null 2>&1
echo "$(date -u +%T) scoring done" >> $O
if [ ! -f weights/staff_$TAG.ckpt ]; then echo "$(date -u +%T) staff model for $TAG not ready; current run left running" >> $O; exit 0; fi
for s in s9switch wd_fullclean_v2 wsync_fullclean_v2; do tmux kill-session -t "=$s" 2>/dev/null; done
tmux send-keys -t "=fullclean_v2:" C-c 2>/dev/null
for i in $(seq 1 15); do tmux has-session -t "=fullclean_v2" 2>/dev/null || break; sleep 2; done
tmux kill-session -t "=fullclean_v2" 2>/dev/null; sleep 3
pgrep -f "^/home/ubuntu/work/env/bin/python .*train.py --config config/fullclean_v2" | xargs -r kill -9 2>/dev/null; sleep 5
echo "$(date -u +%T) current run stopped (checkpoints kept in runs/fullclean_v2); starting $RUN" >> $O
mkdir -p runs/$RUN
tmux new-session -d -s $RUN "cd ~/work/FullPageJazzOMR_ddp2 && export CUDA_VISIBLE_DEVICES=0,1,2,3 WANDB_MODE=offline PYTHONUNBUFFERED=1 && ~/work/env/bin/python train.py --config config/$RUN.gin 2>&1 | tee ~/work/logs/$RUN.log; echo EXIT_CODE=\${PIPESTATUS[0]} >> ~/work/logs/$RUN.log"
tmux new-session -d -s wd_$RUN "~/work/watchdog_ddp.sh $RUN 0,1,2,3 2 FullPageJazzOMR_ddp2"
tmux new-session -d -s s9switch_$TAG "~/work/stage9_switch_run.sh $RUN"
sleep 150
d=$(ls -dt FullPageJazzOMR_ddp2/logs/wandb/offline-run-* | head -1)
tmux new-session -d -s wsync_$RUN "cd ~/work && ~/work/wandb_env/bin/wandb beta sync --live $d 2>&1 | tee logs/wsync/wsync_$RUN.log"
echo "$(date -u +%T) $RUN started" >> $O
