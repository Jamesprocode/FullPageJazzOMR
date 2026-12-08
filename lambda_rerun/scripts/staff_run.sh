#!/bin/bash
# usage: staff_run.sh <tag> <gpu>   Train the staff model for split <tag>, then score the baseline with it on that
# split's test and validation pages (predictions saved).
TAG=$1; GPU=$2; cd ~/work; S=logs/staff_run_$TAG.log
echo "$(date -u +%T) starting staff_$TAG on GPU $GPU" >> $S
tmux new-session -d -s staff_$TAG "cd ~/work/ISMIR-Jazzmus_$TAG && export CUDA_VISIBLE_DEVICES=$GPU WANDB_MODE=offline PYTHONUNBUFFERED=1 && ~/work/env/bin/python train.py --fold 0 --config config/replication/pretrained_syn_medium_$TAG.gin --model_type smt --batch_size 64 --accumulate_grad_batches 1 --lr 5e-4 --epochs 100 --patience 10 2>&1 | tee ~/work/logs/staff_$TAG.log; echo EXIT_CODE=\${PIPESTATUS[0]} >> ~/work/logs/staff_$TAG.log"
until grep -q "EXIT_CODE" logs/staff_$TAG.log 2>/dev/null; do sleep 30; done
if ! grep -q "EXIT_CODE=0" logs/staff_$TAG.log; then echo "$(date -u +%T) staff_$TAG failed" >> $S; exit 1; fi
cp ISMIR-Jazzmus_$TAG/weights/smt/smt_0.ckpt weights/staff_$TAG.ckpt
echo "$(date -u +%T) staff_$TAG done" >> $S
DATA_ROOT=$HOME/work/Jazzmuss_Data_$TAG ./eval_dump.sh ${TAG}_base_test $GPU $HOME/work/weights/staff_$TAG.ckpt "{}" test >> $S
until grep -q -E "EXIT_CODE|Traceback" logs/ed_${TAG}_base_test.log 2>/dev/null; do sleep 20; done
DATA_ROOT=$HOME/work/Jazzmuss_Data_$TAG ./eval_dump.sh ${TAG}_base_val $GPU $HOME/work/weights/staff_$TAG.ckpt "{}" val >> $S
until grep -q -E "EXIT_CODE|Traceback" logs/ed_${TAG}_base_val.log 2>/dev/null; do sleep 20; done
echo "$(date -u +%T) baseline scoring for $TAG finished" >> $S
