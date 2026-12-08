#!/bin/bash
# Stop the current run fullclean_aug (all checkpoints and logs are kept; its stage 9 can be resumed from
# runs/fullclean_aug/last.ckpt) and start the corrected run fullfix_aug on all four GPUs.
# Run ONLY after the author has said so.
set -u; cd ~/work; OLD=fullclean_aug; RUN=fullfix_aug; CODE=FullPageJazzOMR_fix; O=logs/start_$RUN.log
tmux has-session -t "=$RUN" 2>/dev/null && { echo "$RUN is already running"; exit 1; }
echo "$(date -u +%T) state of $OLD before it is stopped:" >> $O
env/bin/python pick_best.py $HOME/work/runs/$OLD logs/$OLD.log >> $O 2>&1; cat logs/stage9_curve_aug.tsv >> $O 2>/dev/null
for s in score_aug score_each_aug wsync_$OLD wd_$OLD s9switch_aug fixtest; do tmux kill-session -t "=$s" 2>/dev/null; done
for i in $(seq 1 30); do tmux ls 2>/dev/null | grep -q "^ed_" || break; sleep 5; done          # let a scoring in flight finish
tmux send-keys -t "=$OLD:" C-c 2>/dev/null
for i in $(seq 1 15); do tmux has-session -t "=$OLD" 2>/dev/null || break; sleep 2; done
tmux kill-session -t "=$OLD" 2>/dev/null; sleep 3
pgrep -f "^/home/ubuntu/work/env/bin/python .*train.py --config config/(fullclean_aug|fixtest)" | xargs -r kill -9 2>/dev/null; sleep 6
echo "$(date -u +%T) $OLD stopped; GPU memory: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader | tr '\n' ' ')" >> $O
mkdir -p runs/$RUN logs/wsync
tmux new-session -d -s $RUN "cd ~/work/$CODE && export CUDA_VISIBLE_DEVICES=0,1,2,3 WANDB_MODE=offline PYTHONUNBUFFERED=1 && ~/work/env/bin/python train.py --config config/$RUN.gin 2>&1 | tee ~/work/logs/$RUN.log; echo EXIT_CODE=\${PIPESTATUS[0]} >> ~/work/logs/$RUN.log"
tmux new-session -d -s wd_$RUN "~/work/watchdog_ddp.sh $RUN 0,1,2,3 2 $CODE"
tmux new-session -d -s s9switch_$RUN "~/work/stage9_switch_fix.sh $RUN $CODE"
tmux new-session -d -s score_each_$RUN "~/work/score_each.sh $RUN 2 Jazzmuss_Data_aug"
echo "$(date -u +%T) $RUN started" >> $O
sleep 150
d=$(ls -dt $CODE/logs/wandb/offline-run-* | head -1)
tmux new-session -d -s wsync_$RUN "cd ~/work && ~/work/wandb_env/bin/wandb beta sync --live $d 2>&1 | tee logs/wsync/wsync_$RUN.log"
echo "$(date -u +%T) live upload started for $d" >> $O
