#!/bin/bash
# usage: watchdog.sh <run_name> <gpu> <current_batch_size>
# If the run's tmux session ends because the GPU ran out of memory, restart it from its last
# checkpoint at the same curriculum stage with half the batch size. Any other ending: do nothing.
RUN=$1; GPU=$2; B=$3; LOG=$HOME/work/logs/$RUN.log; WL=$HOME/work/logs/watchdog_$RUN.log; N=0
echo "$(date -u +%T) watching $RUN (gpu $GPU, batch $B)" >> $WL
while true; do
  sleep 60
  tmux has-session -t "=$RUN" 2>/dev/null && continue
  tailtxt=$(tail -c 20000 "$LOG" | tr "\r" "\n")
  if echo "$tailtxt" | grep -q "EXIT_CODE=0"; then echo "$(date -u +%T) $RUN finished normally" >> $WL; exit 0; fi
  if ! echo "$tailtxt" | grep -qi "out of memory"; then echo "$(date -u +%T) $RUN ended for another reason; not restarting" >> $WL; exit 1; fi
  if [ "$B" -le 1 ] || [ "$N" -ge 4 ]; then echo "$(date -u +%T) $RUN out of memory at batch $B; giving up" >> $WL; exit 1; fi
  STAGE=$(tr "\r" "\n" < "$LOG" | grep -oE "(Curriculum → stage [0-9]+|\[Val\] epoch=[0-9]+  stage=[0-9]+)" | tail -1 | grep -oE "[0-9]+$")
  [ -z "$STAGE" ] && { echo "$(date -u +%T) could not read the stage; not restarting" >> $WL; exit 1; }
  B=$((B / 2)); N=$((N + 1))
  cp $HOME/work/runs/$RUN/last.ckpt $HOME/work/runs/$RUN/resume_oom_$N.ckpt
  echo "$(date -u +%T) $RUN ran out of GPU memory at stage $STAGE; restarting with batch $B" | tee -a $WL >> "$LOG"
  tmux new-session -d -s "$RUN" "cd ~/work/FullPageJazzOMR && export CUDA_VISIBLE_DEVICES=$GPU WANDB_MODE=offline PYTHONUNBUFFERED=1 && ~/work/env/bin/python train.py --config config/$RUN.gin --resume $HOME/work/runs/$RUN/resume_oom_$N.ckpt --resume_stage $STAGE --batch_size $B 2>&1 | tee -a $LOG; echo EXIT_CODE=\${PIPESTATUS[0]} >> $LOG"
done
