#!/bin/bash
# Resume fullclean_aug at stage 3 with validation page img_71 (unfinished transcription) left out of the
# validation list, and the paper's middle-stage schedule (validate every 10 epochs, advance after 5 checks
# without improvement). The 25% validation-SER stop rule, the training list and the test list are unchanged.
set -e
cd ~/work
D=Jazzmuss_Data_aug; RUN=fullclean_aug; C=FullPageJazzOMR_ddp2/config
if tmux has-session -t "=$RUN" 2>/dev/null; then echo "run already active; nothing done"; exit 1; fi
mkdir -p $D/jazzmus_pagecrop_val15/splits
cp $D/jazzmus_pagecrop/splits/train_0.txt $D/jazzmus_pagecrop/splits/test_0.txt $D/jazzmus_pagecrop_val15/splits/
grep -v "img_71_n" $D/jazzmus_pagecrop/splits/val_0.txt > $D/jazzmus_pagecrop_val15/splits/val_0.txt
wc -l $D/jazzmus_pagecrop_val15/splits/*.txt
for g in $RUN ${RUN}_s9; do
  [ -f $C/$g.gin.before_val15 ] || cp $C/$g.gin $C/$g.gin.before_val15
  sed -i -E \
    -e 's#Jazzmuss_Data_aug/jazzmus_pagecrop"#Jazzmuss_Data_aug/jazzmus_pagecrop_val15"#' \
    -e 's#^(DynamicCurriculumAdvancer.patience +=) *[0-9]+#\1 5#' \
    -e 's#^(train_hparams.check_val_every_n_epoch +=) *[0-9]+#\1 10#' \
    -e 's#^(train_paths.wandb_name +=).*#\1 "fullclean_aug_val15"#' $C/$g.gin
  grep -q "val15 (2026-12-07 14:3" $C/$g.gin || sed -i '1i # val15 (2026-12-07 14:30 UTC): validation list without img_71 (unfinished transcription: 1 written staff, 9 empty staves); stage patience 5 and validation every 10 epochs as in the paper config.' $C/$g.gin
  echo "--- $g.gin"; diff $C/$g.gin.before_val15 $C/$g.gin || true
done
cp runs/$RUN/last.ckpt runs/$RUN/resume_val15.ckpt
mv logs/$RUN.log logs/$RUN.stopped_0952.log
echo "$(date -u +%T) resumed at stage 3 from last.ckpt: validation without img_71, patience 5, validation every 10 epochs" > logs/$RUN.log
tmux new-session -d -s $RUN "cd ~/work/FullPageJazzOMR_ddp2 && export CUDA_VISIBLE_DEVICES=0,1,2,3 WANDB_MODE=offline PYTHONUNBUFFERED=1 && ~/work/env/bin/python train.py --config config/$RUN.gin --resume $HOME/work/runs/$RUN/resume_val15.ckpt --resume_stage 3 --batch_size 2 2>&1 | tee -a $HOME/work/logs/$RUN.log; echo EXIT_CODE=\${PIPESTATUS[0]} >> $HOME/work/logs/$RUN.log"
tmux kill-session -t "=wd_$RUN" 2>/dev/null || true
tmux new-session -d -s wd_$RUN "~/work/watchdog_ddp.sh $RUN 0,1,2,3 2 FullPageJazzOMR_ddp2"
echo "started $(date -u +%T)"
