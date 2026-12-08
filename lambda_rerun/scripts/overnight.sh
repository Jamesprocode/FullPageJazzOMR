#!/bin/bash
# 1. At 11:00 UTC (6 AM EST): score the current run's best-on-validation final checkpoint on the test pages.
# 2. Then hand the four GPUs to the single-copy-split run (v3), if its staff model is ready. The current run's
#    checkpoints are kept, so it can be resumed.
cd ~/work; O=logs/overnight.log
t=$(date -u -d "today 11:00" +%s); now=$(date -u +%s); [ $t -gt $now ] && sleep $((t - now))
echo "$(date -u +%T) scoring the current run" >> $O
./final_eval.sh 1100utc 3 > /dev/null 2>&1
echo "$(date -u +%T) scoring done" >> $O
if [ ! -f weights/staff_v3.ckpt ]; then echo "$(date -u +%T) v3 staff model not ready; current run left running" >> $O; exit 0; fi
for s in s9switch wd_fullclean_v2 wsync_fullclean_v2; do tmux kill-session -t "=$s" 2>/dev/null; done
tmux send-keys -t "=fullclean_v2:" C-c 2>/dev/null
for i in $(seq 1 15); do tmux has-session -t "=fullclean_v2" 2>/dev/null || break; sleep 2; done
tmux kill-session -t "=fullclean_v2" 2>/dev/null; sleep 3
pgrep -f "^/home/ubuntu/work/env/bin/python .*train.py --config config/fullclean_v2" | xargs -r kill -9 2>/dev/null; sleep 5
echo "$(date -u +%T) current run stopped (checkpoints kept in runs/fullclean_v2); starting fullclean_v3" >> $O
mkdir -p runs/fullclean_v3
tmux new-session -d -s fullclean_v3 "cd ~/work/FullPageJazzOMR_ddp2 && export CUDA_VISIBLE_DEVICES=0,1,2,3 WANDB_MODE=offline PYTHONUNBUFFERED=1 && ~/work/env/bin/python train.py --config config/fullclean_v3.gin 2>&1 | tee ~/work/logs/fullclean_v3.log; echo EXIT_CODE=\${PIPESTATUS[0]} >> ~/work/logs/fullclean_v3.log"
tmux new-session -d -s wd_fullclean_v3 "~/work/watchdog_ddp.sh fullclean_v3 0,1,2,3 2 FullPageJazzOMR_ddp2"
tmux new-session -d -s s9switch_v3 "~/work/stage9_switch_run.sh fullclean_v3"
sleep 150
d=$(ls -dt FullPageJazzOMR_ddp2/logs/wandb/offline-run-* | head -1)
tmux new-session -d -s wsync_fullclean_v3 "cd ~/work && ~/work/wandb_env/bin/wandb beta sync --live $d 2>&1 | tee logs/wsync/wsync_fullclean_v3.log"
echo "$(date -u +%T) fullclean_v3 started" >> $O
