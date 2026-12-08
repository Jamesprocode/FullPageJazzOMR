# Clean rerun, December 2026

This branch holds the code as it was run for the retraining of the full-page model on leak-free splits
(December 6 to 8, 2026, one machine with 4 GPUs). It starts from commit `217e84b`, whose tree is identical to the
copy that was on the cluster (`SOURCE_COMMIT.txt`).

## What changed relative to the base commit

- `train.py`
  - The token layers (embedding table and output layer) of the staff-level starting checkpoint are copied by token
    name. Before, they were loaded row by row although the two vocabularies order their tokens differently.
  - Training on several GPUs (DDP): a sampler that follows the curriculum stage, a check that all model copies are
    identical, validation on all pages.
  - A check is a fixed number of optimizer steps. The stage-advance rule, the learning-rate override on resume and the
    cosine decay at the final stage are set in the configuration.
  - Every final-stage check keeps its checkpoint; the reported one is chosen afterwards on validation pages.
- `jazzmus/dataset/data_preprocessing.py`: `augment_page`, augmentation for full-page training (it was off before).
- `jazzmus/curriculum/trainer.py`: validation predictions are gathered from all processes.
- `vocab/`: the vocabulary files used by the rerun.
- `eval_env.py`: the evaluation script (`test/eval_for_significance.py`) with its paths read from the environment.
- `tests/`: CPU checks for the token transfer, the augmentation and the stage logic.

## Configurations (`config/`)

- `fullfix_v3.gin`, `fullfix_v3_s9.gin`: the full-replay run on the single-copy split (stages 1 to 8, then the final
  stage). `fullfix_v3_half.gin` is the fallback with half the batch and half the learning rate.
- `*.before_rules2`: the same files as they were before the stage-advance rule was changed during stage 3.
- The other files belong to earlier runs and side tests (`fullclean_*`, `clean_r100_*`, `fullfix_aug*`, `probe_lr_*`,
  `fixtest`, `ddp_test`, `s9_dryrun`, `val_test`).

## `lambda_rerun/`

- `splits/`: the split lists. `Jazzmuss_Data_v3` is the single-copy split: validation and test pieces have one
  handwritten copy each, and no version of them, handwritten or synthetic, is in training. `Jazzmuss_Data_aug` is
  an earlier leak-free split. `Jazzmuss_Data/*_clean` is the original split with every version of the held-out
  pieces removed from training; the other lists under `Jazzmuss_Data` are the original ones.
- `scripts/`: the helper scripts as they were on the machine. Paths are absolute (`/home/ubuntu/work`).
  - Splits: `build_v3.py`, `build_split.py`, `make_clean_splits.py`, `make_clean_staff.py`, `*_split.json`, `*_ids.json`.
  - Launching and switching stages: `start_fix_run*.sh`, `stage9_switch_fix.sh`, `restart_rules.sh`, `watchdog_fix.sh`.
  - Scoring: `eval_dump.py`, `eval_dump.sh`, `score_some.sh`, `pick_best2.py`, `report_s9.py`.
  - Analysis: `chord_why.py`, `chord_leak.py`.

The staff-level models were retrained with the code of the staff-level repository; only the scripts that prepared
their data are here.
