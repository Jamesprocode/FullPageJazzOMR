#!/bin/bash
# usage: restart_rules.sh <run> <patience> <line>
# Restart <run> from its latest checkpoint at its current stage with a new patience and a new stop-and-advance line
# (the author's decision). Everything else is unchanged. The stage's counters start again from the restart.
set -u; RUN=$1; PAT=$2; LINE=$3; cd ~/work; CODE=FullPageJazzOMR_fix; C=$CODE/config; L=logs/$RUN.log; O=logs/start_$RUN.log
tmux has-session -t "=$RUN" 2>/dev/null || { echo "$RUN is not running"; exit 1; }
grep -q "restarted at stage 9" $L && { echo "$RUN is already at stage 9; not touching it"; exit 1; }
for g in $RUN ${RUN}_half ${RUN}_s9; do
  [ -f $C/$g.gin.before_rules2 ] || cp $C/$g.gin $C/$g.gin.before_rules2
  sed -i -E -e "s#^(DynamicCurriculumAdvancer.ser_threshold +=) *[0-9.]+#\1 $LINE#" -e "s#^(run_extras.advance_patience +=) *[0-9]+#\1 $PAT#" $C/$g.gin
  echo "$g.gin: $(grep -E '^DynamicCurriculumAdvancer.ser_threshold|^run_extras.advance_patience' $C/$g.gin | tr -s ' ' | tr '\n' ';')"
done
tmux kill-session -t "=wd_$RUN" 2>/dev/null
STAGE=$(tr "\r" "\n" < $L | grep -oE "(Curriculum → stage [0-9]+|\[Val\] epoch=[0-9]+  stage=[0-9]+)" | tail -1 | grep -oE "[0-9]+$")
[ -n "$STAGE" ] && [ "$STAGE" -lt 9 ] || { echo "could not read the stage ($STAGE); nothing stopped"; tmux new-session -d -s wd_$RUN "~/work/watchdog_fix.sh $RUN 0,1,2,3 2 $CODE"; exit 1; }
tmux send-keys -t "=$RUN:" C-c 2>/dev/null
for i in $(seq 1 15); do tmux has-session -t "=$RUN" 2>/dev/null || break; sleep 2; done
tmux kill-session -t "=$RUN" 2>/dev/null; sleep 3
pgrep -f "^/home/ubuntu/work/env/bin/python .*train.py --config config/$RUN" | xargs -r kill -9 2>/dev/null; sleep 6
cp runs/$RUN/last.ckpt runs/$RUN/resume_rules2.ckpt
MSG="$(date -u +%T) rules changed by the author: patience $PAT checks, line $LINE; resumed at stage $STAGE from the latest checkpoint"
echo "$MSG" | tee -a $O >> $L
tmux new-session -d -s $RUN "cd ~/work/$CODE && export CUDA_VISIBLE_DEVICES=0,1,2,3 WANDB_MODE=offline PYTHONUNBUFFERED=1 && ~/work/env/bin/python train.py --config config/$RUN.gin --resume $HOME/work/runs/$RUN/resume_rules2.ckpt --resume_stage $STAGE --batch_size 2 2>&1 | tee -a $HOME/work/$L; echo EXIT_CODE=\${PIPESTATUS[0]} >> $HOME/work/$L"
tmux new-session -d -s wd_$RUN "~/work/watchdog_fix.sh $RUN 0,1,2,3 2 $CODE"
echo "$MSG"; echo "GPU memory before the new start: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader | tr '\n' ' ')"
