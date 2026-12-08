#!/bin/bash
# usage: launch_train.sh <run_name> <gpu_index>   (runs inside its own tmux session, one GPU each)
set -e
RUN=$1; GPU=$2
cd ~/work/FullPageJazzOMR
mkdir -p ~/work/runs/$RUN ~/work/logs
tmux new-session -d -s "$RUN" "cd ~/work/FullPageJazzOMR && export CUDA_VISIBLE_DEVICES=$GPU WANDB_MODE=offline WANDB_DIR=$HOME/work/runs/$RUN PYTHONUNBUFFERED=1 && ~/work/env/bin/python train.py --config config/$RUN.gin 2>&1 | tee ~/work/logs/$RUN.log; echo EXIT_CODE=\${PIPESTATUS[0]} >> ~/work/logs/$RUN.log"
echo "started $RUN on GPU $GPU"
