#!/bin/bash
# usage: final_eval.sh <tag> [gpu]    Pick the final-stage checkpoint with the best validation SER, score it on the
# 32 test pages, and compare with the clean baseline on one common ground truth.
TAG=$1; GPU=${2:-3}; cd ~/work; O=logs/final_eval_$TAG.log
env/bin/python pick_best.py runs/fullclean_v2 logs/fullclean_v2.log > $O 2>&1 || { cat $O; exit 1; }
BEST=$(grep "^BEST" $O | awk '{print $2}'); echo "evaluating $BEST" >> $O
./eval_dump.sh clean_$TAG $GPU none "{\"clean_model\":\"$BEST\"}" test >> $O
until grep -q -E "EXIT_CODE|Traceback" logs/ed_clean_$TAG.log 2>/dev/null; do sleep 15; done
tr "\r" "\n" < logs/ed_clean_$TAG.log | grep -E "RESULT|EXIT_CODE|Traceback" >> $O
nice -n 10 env/bin/python rescore.py eval_dump/rescored_$TAG.csv eval_dump/clean_base_and_submitted.json eval_dump/clean_$TAG.json 2>&1 | grep -v -E "Warning|warnings.warn|pydantic" >> $O
echo "DONE $(date -u +%T)" >> $O; cat $O
