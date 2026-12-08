#!/bin/bash
# usage: watchdog_fix.sh <run_name> <gpu_list e.g. 0,1,2,3> <per_gpu_batch> <code_dir>
# If the run dies because a GPU ran out of memory, restart it from its last checkpoint at the same curriculum stage
# with half the per-GPU batch size AND half the learning rate (config/<run>_half.gin). Any other ending: do nothing.
# Also ends a run that is stuck after an out-of-memory error in one process (log silent for 3 minutes).
RUN=$1; GPUS=$2; B=$3; CODE=$4
LOG=$HOME/work/logs/$RUN.log; WL=$HOME/work/logs/watchdog_$RUN.log; N=0
echo "$(date -u +%T) watching $RUN (gpus $GPUS, per-GPU batch $B; on out-of-memory: half batch and half learning rate)" >> $WL
while true; do
  sleep 60
  if tmux has-session -t "=$RUN" 2>/dev/null; then
    age=$(( $(date +%s) - $(stat -c %Y "$LOG") ))
    if [ "$age" -gt 180 ] && tail -c 60000 "$LOG" | tr "\r" "\n" | grep -qi "out of memory"; then
      echo "$(date -u +%T) $RUN is stuck after an out-of-memory error (log silent for ${age}s); ending its processes" >> $WL
      pkill -9 -f "^$HOME/work/env/bin/python .*train\.py --config config/$RUN" 2>/dev/null
    fi
    continue
  fi
  tailtxt=$(tail -c 60000 "$LOG" | tr "\r" "\n")
  if echo "$tailtxt" | grep -q "EXIT_CODE=0"; then echo "$(date -u +%T) $RUN finished normally" >> $WL; exit 0; fi
  if ! echo "$tailtxt" | grep -qi "out of memory"; then echo "$(date -u +%T) $RUN ended for another reason; not restarting" >> $WL; exit 1; fi
  if [ "$B" -le 1 ] || [ "$N" -ge 3 ]; then echo "$(date -u +%T) $RUN out of memory at per-GPU batch $B; giving up" >> $WL; exit 1; fi
  STAGE=$(tr "\r" "\n" < "$LOG" | grep -oE "(Curriculum → stage [0-9]+|Curriculum → FINAL stage [0-9]+|\[Val\] epoch=[0-9]+  stage=[0-9]+)" | tail -1 | grep -oE "[0-9]+$")
  [ -z "$STAGE" ] && { echo "$(date -u +%T) could not read the stage; not restarting" >> $WL; exit 1; }
  pkill -9 -f "^$HOME/work/env/bin/python .*train\.py --config config/$RUN" 2>/dev/null; sleep 5      # leftover processes of the dead run
  B=$((B / 2)); N=$((N + 1))
  CFG=config/$RUN.gin; [ -f $HOME/work/$CODE/config/${RUN}_half.gin ] && CFG=config/${RUN}_half.gin
  cp $HOME/work/runs/$RUN/last.ckpt $HOME/work/runs/$RUN/resume_oom_$N.ckpt
  echo "$(date -u +%T) $RUN ran out of GPU memory at stage $STAGE; restarting with per-GPU batch $B and $CFG" | tee -a $WL >> "$LOG"
  tmux new-session -d -s "$RUN" "cd ~/work/$CODE && export CUDA_VISIBLE_DEVICES=$GPUS WANDB_MODE=offline PYTHONUNBUFFERED=1 && ~/work/env/bin/python train.py --config $CFG --resume $HOME/work/runs/$RUN/resume_oom_$N.ckpt --resume_stage $STAGE --batch_size $B 2>&1 | tee -a $LOG; echo EXIT_CODE=\${PIPESTATUS[0]} >> $LOG"
done
