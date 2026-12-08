#!/bin/bash
for r in Jazzmuss_Data Jazzmuss_Data_aug Jazzmuss_Data_v3; do
  f=$HOME/work/$r/jazzmus_pagecrop/splits/val_0.txt
  echo "$r: staves per validation page: $(sed -E 's/.*img_([0-9]+)_n([0-9]+)\.jpg.*/\1 \2/' $f | sort -k1,1n -k2,2n | awk '{m[$1]=$2} END{for(p in m) printf "img_%s:%s ", p, m[p]}')"
done
