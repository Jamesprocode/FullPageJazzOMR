#!/bin/bash
# One-screen status. Usage: status.sh [all]   (default: only runs that are still going)
cd ~/work
date -u +"%F %T UTC"
for f in logs/fullclean_v2.log logs/fullclean_ddp.log logs/fullclean_b8_t100.log logs/clean_*.log; do
  [ -f "$f" ] || continue
  r=$(basename $f .log)
  tmux has-session -t "=$r" 2>/dev/null && live=RUNNING || live=stopped
  [ "$live" = stopped ] && [ "$1" != all ] && continue
  ep=$(tr "\r" "\n" < $f | grep -oE "Epoch [0-9]+:" | tail -1)
  st=$(tr "\r" "\n" < $f | grep -E "\[Curriculum\]|\[EarlyStop\]" | tail -1 | sed -E "s/.*(\[(Curriculum|EarlyStop)\].*)/\1/" | cut -c1-105)
  stages=$(tr "\r" "\n" < $f | grep -E "Stage [0-9]+ checkpoint saved" | sed -E "s/.*Stage ([0-9]+) checkpoint saved.*best val\/ser=([0-9.]+).*/s\1=\2/" | awk '!s[$0]++' | tr "\n" " ")
  fin=$(tr "\r" "\n" < $f | grep -E "Best-val/ser checkpoint now active|Early stopping triggered|EXIT_CODE|Traceback|model copies differ" | tail -1 | cut -c1-90)
  et=$(tr "\r" "\n" < $f | grep -E "Epoch [0-9]+: 100%" | tail -1 | grep -oE "\[[0-9:]+<" | tr -d "[<")
  echo "$r [$live] | $ep (last epoch took $et) | $st | done: $stages| $fin"
done
ls --time-style=+%H:%M -la runs/fullclean_v2/*stage[0-9].ckpt 2>/dev/null | awk '{print $6, $7}' | sed "s#runs/fullclean_v2/pagecrop_fold0_##" | tr "\n" " "; echo
cat logs/watchdog_fullclean_v2.log 2>/dev/null | tail -2
nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader | tr "\n" ";"; echo
