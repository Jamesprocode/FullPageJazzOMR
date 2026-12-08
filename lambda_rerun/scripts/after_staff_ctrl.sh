#!/bin/bash
# when the control staff model finishes: score the baseline with it on the test pages (predictions saved)
cd ~/work
until grep -q "EXIT_CODE" logs/staff_ctrl.log; do sleep 20; done
grep -q "EXIT_CODE=0" logs/staff_ctrl.log || exit 1
cp ISMIR-Jazzmus_ctrl/weights/smt/smt_0.ckpt weights/staff_ctrl.ckpt
./eval_dump.sh base_staff_ctrl 1 $HOME/work/weights/staff_ctrl.ckpt "{}" test
