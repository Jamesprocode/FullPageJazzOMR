#!/bin/bash
# usage: eval_one.sh <name> <gpu> <staff_ckpt_for_baseline> '<json {label: full-page ckpt}>'
# Runs the paper's evaluation (baseline + listed full-page checkpoints) on the 32 test pages.
set -e
NAME=$1; GPU=$2; BASE=$3; CK=$4
mkdir -p ~/work/eval/$NAME ~/work/logs
tmux new-session -d -s "eval_$NAME" "cd ~/work/FullPageJazzOMR && export CUDA_VISIBLE_DEVICES=$GPU PYTHONUNBUFFERED=1 EV_DATA=$HOME/work/Jazzmuss_Data EV_YOLO=$HOME/work/weights/yolov11s_20241108.pt EV_BASE_SMT=$BASE EV_CKPTS='$CK' && ~/work/env/bin/python eval_env.py --out_csv ~/work/eval/$NAME/per_page.csv --out_md ~/work/eval/$NAME/significance.md 2>&1 | tee ~/work/logs/eval_$NAME.log; echo EXIT_CODE=\${PIPESTATUS[0]} >> ~/work/logs/eval_$NAME.log"
echo "started eval_$NAME on GPU $GPU"
