#!/bin/bash
# usage: switch_now.sh <tag>
# 1. Score the current run (fullclean_v2) at its best-on-validation final checkpoint, on the paper's test pages.
# 2. As soon as the staff model for split <tag> exists, stop the current run (checkpoints kept) and start the
#    full-page run on split <tag> on all four GPUs.
# 3. Score the new run at 13:00 and 15:00 UTC (8 and 10 AM EST).
TAG=$1; RUN=fullclean_$TAG; cd ~/work; O=logs/switch_now.log
echo "$(date -u +%T) scoring the current run before it is stopped" >> $O
./final_eval_run.sh fullclean_v2 v2_prestop 2 Jazzmuss_Data eval_dump/clean_base_and_submitted.json
echo "$(date -u +%T) scoring done; waiting for weights/staff_$TAG.ckpt" >> $O
until [ -f weights/staff_$TAG.ckpt ]; do
  if grep -q "EXIT_CODE=[1-9]" logs/staff_$TAG.log 2>/dev/null; then echo "$(date -u +%T) staff_$TAG failed; current run left running" >> $O; exit 1; fi
  sleep 20
done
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
for hm in 13:00 15:00; do
  t=$(date -u -d "today $hm" +%s); now=$(date -u +%s); [ $t -gt $now ] && sleep $((t - now))
  ./final_eval_run.sh $RUN ${TAG}_$(echo $hm | tr -d :)utc 3 Jazzmuss_Data_$TAG eval_dump/${TAG}_base_test.json
  echo "$(date -u +%T) scored $RUN ($hm)" >> $O
done
