#!/bin/bash
# Score the best-on-validation final-stage checkpoint on the test pages at 11:00 and 13:00 UTC (6 and 8 AM EST).
cd ~/work
for hm in 11:00 13:00; do
  t=$(date -u -d "today $hm" +%s); now=$(date -u +%s); [ $t -gt $now ] && sleep $((t - now))
  ./final_eval.sh $(echo $hm | tr -d :)utc 3 > /dev/null 2>&1
done
