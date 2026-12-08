#!/bin/bash
# Stage-9 monitor: score EVERY final-stage checkpoint of fullclean_aug on the 32 August test pages as it appears and
# keep one table in logs/stage9_curve_aug.tsv. Monitoring only: the checkpoint that is reported is still the one with
# the best VALIDATION SER (pick_best.py); this table must not be used to choose it.
# usage: score_each_aug.sh [gpu]      (does nothing until the run has been restarted at stage 9)
cd ~/work; RUN=fullclean_aug; T=logs/stage9_curve_aug.tsv; GPU=${1:-2}
[ -f $T ] || printf "epoch\ttest_cer\ttest_ser\ttest_ler\ttest_root_ser\ttest_chord_ser\tscored_utc\n" > $T
until grep -q "restarted at stage 9" logs/$RUN.log 2>/dev/null; do sleep 60; done
get() { echo "$1" | grep -oE " $2=[0-9.]+" | head -1 | cut -d= -f2; }
while true; do
  for f in $(ls runs/$RUN/final_epoch*.ckpt 2>/dev/null | sort); do
    e=$(basename $f .ckpt | sed -E 's/final_epoch0*//')
    grep -q "^$e	" $T && continue
    s1=$(stat -c %s $f); sleep 20; s2=$(stat -c %s $f); [ "$s1" = "$s2" ] || continue     # still being written
    N=s9_e$e
    DATA_ROOT=$HOME/work/Jazzmuss_Data_aug ./eval_dump.sh $N $GPU none "{\"clean_model\":\"$HOME/work/$f\"}" test > /dev/null
    until grep -q -E "EXIT_CODE|Traceback" logs/ed_$N.log 2>/dev/null; do sleep 10; done
    r=$(tr "\r" "\n" < logs/ed_$N.log | grep "RESULT clean_model" | tail -1)
    printf "%s\t%s\t%s\t%s\t%s\t%s\t%s\n" "$e" "$(get "$r" cer)" "$(get "$r" ser)" "$(get "$r" ler)" "$(get "$r" root_ser)" "$(get "$r" chord_ser)" "$(date -u +%T)" >> $T
  done
  tmux has-session -t "=$RUN" 2>/dev/null || break
  sleep 60
done
