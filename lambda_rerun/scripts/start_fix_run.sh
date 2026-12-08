#!/bin/bash
# usage: start_fix_run.sh <old_run> <new_run> <data_root_name>
# Stop <old_run> and its helpers (checkpoints and logs are kept) and start the corrected run <new_run> on all four
# GPUs from config/<new_run>.gin in ~/work/FullPageJazzOMR_fix. Run ONLY after the author has said so.
set -u; OLD=$1; RUN=$2; DR=$3; cd ~/work; CODE=FullPageJazzOMR_fix; O=logs/start_$RUN.log
tmux has-session -t "=$RUN" 2>/dev/null && { echo "$RUN is already running"; exit 1; }
[ -f $CODE/config/$RUN.gin ] && [ -f $CODE/config/${RUN}_s9.gin ] && [ -d $DR/jazzmus_fullpage/splits ] || { echo "config or data missing for $RUN"; exit 1; }
echo "$(date -u +%T) stopping $OLD; its curve so far:" >> $O
tr "\r" "\n" < logs/$OLD.log | grep -oE "\[Curriculum\] stage=[0-9]/9  val/ser=[0-9.]+" | uniq | awk '{split($2,s,"[=/]"); split($3,v,"="); st=s[2]; n[st]++; vals[st]=vals[st]" "v[2]} END{for(k=1;k<=9;k++) if(n[k]) print "  stage "k": "n[k]" checks:"vals[k]}' >> $O
for s in score_each_$OLD wsync_$OLD wd_$OLD s9switch_$OLD probe_5e5 probe_2e5 probe_1e5; do tmux kill-session -t "=$s" 2>/dev/null; done
pgrep -f "^/home/ubuntu/work/env/bin/python .*train.py --config config/probe_lr_" | xargs -r kill -9 2>/dev/null
for i in $(seq 1 30); do tmux ls 2>/dev/null | grep -q "^ed_" || break; sleep 5; done
tmux send-keys -t "=$OLD:" C-c 2>/dev/null
for i in $(seq 1 15); do tmux has-session -t "=$OLD" 2>/dev/null || break; sleep 2; done
tmux kill-session -t "=$OLD" 2>/dev/null; sleep 3
pgrep -f "^/home/ubuntu/work/env/bin/python .*train.py --config config/$OLD" | xargs -r kill -9 2>/dev/null; sleep 6
echo "$(date -u +%T) $OLD stopped; GPU memory: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader | tr '\n' ' ')" >> $O
mkdir -p runs/$RUN logs/wsync
tmux new-session -d -s $RUN "cd ~/work/$CODE && export CUDA_VISIBLE_DEVICES=0,1,2,3 WANDB_MODE=offline PYTHONUNBUFFERED=1 && ~/work/env/bin/python train.py --config config/$RUN.gin 2>&1 | tee ~/work/logs/$RUN.log; echo EXIT_CODE=\${PIPESTATUS[0]} >> ~/work/logs/$RUN.log"
tmux new-session -d -s wd_$RUN "~/work/watchdog_ddp.sh $RUN 0,1,2,3 2 $CODE"
tmux new-session -d -s s9switch_$RUN "~/work/stage9_switch_fix.sh $RUN $CODE"
tmux new-session -d -s score_each_$RUN "~/work/score_each.sh $RUN 2 $DR"
echo "$(date -u +%T) $RUN started" >> $O
sleep 150
d=$(ls -dt $CODE/logs/wandb/offline-run-* | head -1)
tmux new-session -d -s wsync_$RUN "cd ~/work && ~/work/wandb_env/bin/wandb beta sync --live $d 2>&1 | tee logs/wsync/wsync_$RUN.log"
echo "$(date -u +%T) live upload started for $d" >> $O
