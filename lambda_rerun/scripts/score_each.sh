#!/bin/bash
# usage: score_each.sh <run> <gpu> <data_root_name>
# Stage-9 monitor: score EVERY final-stage checkpoint of <run> on its split's test pages as it appears; one table in
# logs/stage9_curve_<run>.tsv. Monitoring only: the checkpoint that is reported is the one with the best VALIDATION
# SER (pick_best.py); this table must not be used to choose it.
RUN=$1; GPU=${2:-2}; DR=${3:-Jazzmuss_Data_aug}; cd ~/work; T=logs/stage9_curve_$RUN.tsv
[ -f $T ] || printf "epoch\ttest_cer\ttest_ser\ttest_ler\ttest_root_ser\ttest_chord_ser\tscored_utc\n" > $T
until grep -q "restarted at stage 9" logs/$RUN.log 2>/dev/null; do sleep 60; done
get() { echo "$1" | grep -oE " $2=[0-9.]+" | head -1 | cut -d= -f2; }
while true; do
  for f in $(ls runs/$RUN/final_epoch*.ckpt 2>/dev/null | sort); do
    e=$(basename $f .ckpt | sed -E 's/final_epoch0*//'); [ -z "$e" ] && e=0
    grep -q "^$e	" $T && continue
    s1=$(stat -c %s $f); sleep 20; s2=$(stat -c %s $f); [ "$s1" = "$s2" ] || continue
    N=s9_${RUN}_e$e
    DATA_ROOT=$HOME/work/$DR ./eval_dump.sh $N $GPU none "{\"clean_model\":\"$HOME/work/$f\"}" test > /dev/null
    until grep -q -E "EXIT_CODE|Traceback" logs/ed_$N.log 2>/dev/null; do sleep 10; done
    r=$(tr "\r" "\n" < logs/ed_$N.log | grep "RESULT clean_model" | tail -1)
    printf "%s\t%s\t%s\t%s\t%s\t%s\t%s\n" "$e" "$(get "$r" cer)" "$(get "$r" ser)" "$(get "$r" ler)" "$(get "$r" root_ser)" "$(get "$r" chord_ser)" "$(date -u +%T)" >> $T
  done
  tmux has-session -t "=$RUN" 2>/dev/null || break
  sleep 60
done
