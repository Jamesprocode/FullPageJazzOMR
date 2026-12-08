#!/bin/bash
# usage: final_eval_run.sh <run> <tag> <gpu> <data_root_name> <baseline_dump.json>
# Pick the final-stage checkpoint of <run> with the best validation SER, score it on that split's test pages,
# and compare with the baseline on one common ground truth.
RUN=$1; TAG=$2; GPU=$3; DR=$4; BASE=$5; cd ~/work; O=logs/final_eval_$TAG.log
env/bin/python pick_best.py $HOME/work/runs/$RUN logs/$RUN.log > $O 2>&1 || { echo "FAILED to pick a checkpoint" >> $O; echo "DONE $(date -u +%T)" >> $O; exit 1; }
BEST=$(grep "^BEST" $O | awk '{print $2}'); echo "evaluating $BEST" >> $O
DATA_ROOT=$HOME/work/$DR ./eval_dump.sh model_$TAG $GPU none "{\"clean_model\":\"$BEST\"}" test >> $O
until grep -q -E "EXIT_CODE|Traceback" logs/ed_model_$TAG.log 2>/dev/null; do sleep 15; done
tr "\r" "\n" < logs/ed_model_$TAG.log | grep -E "RESULT|EXIT_CODE|Traceback" >> $O
nice -n 10 env/bin/python rescore.py eval_dump/rescored_$TAG.csv $BASE eval_dump/model_$TAG.json 2>&1 | grep -v -E "Warning|warnings.warn|pydantic" >> $O
echo "DONE $(date -u +%T)" >> $O
