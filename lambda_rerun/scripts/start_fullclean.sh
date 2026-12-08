#!/bin/bash
# Runs on the Lambda machine. When the corrected staff model finishes: start the fully clean full-page run
# (init = corrected staff model, corrected training lists) on GPU 1, then score the baseline with both new staff models on GPU 3.
cd ~/work
log() { echo "$(date -u +%T) $*" >> logs/auto_after_staff.log; }
until grep -q "EXIT_CODE" logs/staff_clean.log; do sleep 20; done
if ! grep -q "EXIT_CODE=0" logs/staff_clean.log; then log "staff_clean failed; nothing started"; exit 1; fi
cp ISMIR-Jazzmus/weights/smt/smt_0.ckpt weights/staff_clean.ckpt
log "staff_clean done; checkpoint copied: $(sha256sum weights/staff_clean.ckpt | cut -c1-16)"
./launch_train.sh fullclean_b8_t100 1 >> logs/auto_after_staff.log 2>&1
tmux new-session -d -s wd_fullclean "~/work/watchdog.sh fullclean_b8_t100 1 8"
./eval_one.sh base_staff_clean 3 $HOME/work/weights/staff_clean.ckpt '{}' >> logs/auto_after_staff.log 2>&1
until grep -q "EXIT_CODE" logs/staff_orig.log; do sleep 20; done
if grep -q "EXIT_CODE=0" logs/staff_orig.log; then
  cp ISMIR-Jazzmus_orig/weights/smt/smt_0.ckpt weights/staff_orig.ckpt
  ./eval_one.sh base_staff_orig 3 $HOME/work/weights/staff_orig.ckpt '{}' >> logs/auto_after_staff.log 2>&1
  log "staff_orig done; baseline evals started"
else log "staff_orig failed"; fi
