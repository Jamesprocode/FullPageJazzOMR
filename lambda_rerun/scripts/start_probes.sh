#!/bin/bash
# Learning-rate probe (side test; the main run is not touched): three single-GPU jobs start from the main run's
# stage-1 checkpoint and train stage 2 with learning rates 5e-5 (control), 2e-5 and 1e-5. Same data, same batch of 8,
# same 1000-step checks. Each writes to its own folder runs/probe_lr_<tag>.
set -e; cd ~/work; C=FullPageJazzOMR_fix/config
SRC=runs/fullfix_aug/pagecrop_fold0_stage1.ckpt; [ -f $SRC ] || { echo "no stage-1 checkpoint"; exit 1; }
i=0
for spec in "5e5:5e-5:1" "2e5:2e-5:2" "1e5:1e-5:3"; do
  tag=${spec%%:*}; rest=${spec#*:}; lr=${rest%%:*}; gpu=${rest#*:}
  tmux has-session -t "=probe_$tag" 2>/dev/null && { echo "probe_$tag already running"; continue; }
  mkdir -p runs/probe_lr_$tag; cp $SRC runs/probe_lr_$tag/start.ckpt
  sed -E -e "s#^train_paths.weights_dir .*#train_paths.weights_dir          = \"/home/ubuntu/work/runs/probe_lr_$tag\"#" \
         -e "s#^train_paths.wandb_name .*#train_paths.wandb_name           = \"probe_lr_$tag\"#" \
         -e "s#^DynamicCurriculumAdvancer.patience .*#DynamicCurriculumAdvancer.patience       = 100#" \
         -e "s#^train_hparams.batch_size .*#train_hparams.batch_size                = 8#" \
         -e "s#^train_hparams.num_workers .*#train_hparams.num_workers               = 16#" \
         -e "s#^run_extras.advance_patience .*#run_extras.advance_patience        = 0#" \
         -e "s#^run_extras.advance_max_checks .*#run_extras.advance_max_checks      = 0#" \
         -e "s#^run_extras.lr_override .*#run_extras.lr_override             = $lr#" \
         -e "1s#.*#\# probe_lr_$tag (2026-12-07): side test of the learning rate at stage 2, from the main run's stage-1 checkpoint; lr $lr; no stage advance.#" \
         $C/fullfix_aug.gin > $C/probe_lr_$tag.gin
  tmux new-session -d -s probe_$tag "cd ~/work/FullPageJazzOMR_fix && export CUDA_VISIBLE_DEVICES=$gpu WANDB_MODE=offline PYTHONUNBUFFERED=1 && ~/work/env/bin/python train.py --config config/probe_lr_$tag.gin --resume $HOME/work/runs/probe_lr_$tag/start.ckpt --resume_stage 2 --batch_size 8 2>&1 | tee ~/work/logs/probe_lr_$tag.log; echo EXIT_CODE=\${PIPESTATUS[0]} >> ~/work/logs/probe_lr_$tag.log"
  echo "probe_$tag started on GPU $gpu with lr $lr"
done
grep -n "weights_dir\|lr_override\|patience\|batch_size  \|steps_per_check" $C/probe_lr_2e5.gin | cut -c1-110
