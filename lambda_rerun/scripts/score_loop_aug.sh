#!/bin/bash
# Once fullclean_aug has been restarted at stage 9: every 90 minutes, take the final-stage checkpoint with the best
# validation SER (validation pages only) and score it on the 32 August test pages, next to the August baseline on
# the same pages (eval_dump/aug_base_test.json). Results: logs/final_eval_aug_<HHMM>utc.log
cd ~/work; L=logs/fullclean_aug.log; O=logs/score_loop_aug.log
echo "$(date -u +%T) waiting for stage 9" >> $O
until grep -q "restarted at stage 9" $L 2>/dev/null; do sleep 60; done
echo "$(date -u +%T) stage 9 running; scoring every 90 minutes" >> $O
while true; do
  sleep 5400
  T=aug_$(date -u +%H%M)utc
  ./final_eval_run.sh fullclean_aug $T 3 Jazzmuss_Data_aug eval_dump/aug_base_test.json
  echo "$(date -u +%T) scored ($T): $(grep -E '^BEST|RESULT' logs/final_eval_$T.log | tr '\n' ' ' | cut -c1-300)" >> $O
  tmux has-session -t "=fullclean_aug" 2>/dev/null || { echo "$(date -u +%T) run has ended; last scoring done" >> $O; break; }
done
