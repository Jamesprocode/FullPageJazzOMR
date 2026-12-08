#!/bin/bash
# usage: eval_dump.sh <name> <gpu> <staff_ckpt_for_baseline | none> '<json {label: ckpt}>' [split]
NAME=$1; GPU=$2; BASE=$3; CK=$4; SPLIT=${5:-test}
mkdir -p ~/work/eval_dump ~/work/logs
SKIP=0; [ "$BASE" = none ] && { SKIP=1; BASE=$HOME/work/weights/staff_clean.ckpt; }
tmux new-session -d -s "ed_$NAME" "cd ~/work/FullPageJazzOMR && export CUDA_VISIBLE_DEVICES=$GPU PYTHONUNBUFFERED=1 EV_DATA=${DATA_ROOT:-$HOME/work/Jazzmuss_Data} EV_YOLO=$HOME/work/weights/yolov11s_20241108.pt EV_BASE_SMT=$BASE EV_CKPTS='$CK' EV_SPLIT=$SPLIT EV_SKIP_BASELINE=$SKIP EV_OUT=$HOME/work/eval_dump/$NAME.json && ~/work/env/bin/python ~/work/eval_dump.py 2>&1 | tee ~/work/logs/ed_$NAME.log; echo EXIT_CODE=\${PIPESTATUS[0]} >> ~/work/logs/ed_$NAME.log"
echo "started ed_$NAME on GPU $GPU ($SPLIT)"
