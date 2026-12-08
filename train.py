"""
Full-page curriculum training — page-crop strategy.

Trains from the Phase-1 system-level checkpoint using pre-computed N-system
page crops. Curriculum progresses from N=1 to N=max_n over CL stages.

Run from the FullPageJazzOMR/ project root:
    python train.py \\
        --config config/pagecrop_2stage.gin \\
        --checkpoint ../ISMIR-Jazzmus/weights/smt/smt_0.ckpt \\
        --fold 0

    # Override gin hparams on the CLI:
    python train.py --config ... --lr 1e-5 --accumulate_grad_batches 32
"""

import gc
import math
import os
import sys
from pathlib import Path

import fire
import gin
import torch
from torch.nn import Conv1d

import lightning.pytorch as L
from lightning.pytorch import Trainer, seed_everything
from lightning.pytorch.callbacks import (
    Callback,
    LearningRateMonitor,
    ModelCheckpoint,
)
from lightning.pytorch.loggers import WandbLogger
from torch.utils.data import DataLoader

# Allow running from project root without installing the package
sys.path.insert(0, str(Path(__file__).parent))

from datasets.page_crop_dataset import PageCropDataset
from jazzmus.curriculum.trainer import CurriculumSMTTrainer
from jazzmus.dataset.smt_dataset import batch_preparation_img2seq
from jazzmus.dataset.smt_dataset_utils import check_and_retrieveVocabulary


# ── gin-configurable hyperparameter holders ────────────────────────────────────

@gin.configurable
def train_hparams(
    lr: float = 5e-5,
    accumulate_grad_batches: int = 64,
    batch_size: int = 1,
    val_batch_size: int = 1,
    num_workers: int = 4,
    check_val_every_n_epoch: int = 5,
):
    """Gin-configurable training hyperparameters. CLI args override gin values."""
    return lr, accumulate_grad_batches, batch_size, val_batch_size, num_workers, check_val_every_n_epoch


@gin.configurable
def run_extras(
    augment: bool = False,                 # training-time image augmentation (page version of the staff-level recipe)
    steps_per_check: int = 0,              # > 0: one "epoch" = this many optimizer steps, drawn in successive shuffled passes over the stage list
    advance_after_pass: int = 0,           # > 0: a stage ends this many validation checks after (and including) its first check under the threshold
    advance_patience: int = 0,             # > 0: a stage ends after this many consecutive checks without a new best, once its best is under the threshold; a check above the threshold does not restart the count
    advance_max_checks: int = 0,           # with advance_patience: at most this many checks after the first one under the threshold (0 = no limit)
    lr_decay_steps: int = 0,               # on resume, > 0: cosine decay of the learning rate over this many optimizer steps, then constant
    lr_decay_floor: float = 0.1,           # the decay ends at this fraction of the starting rate
    decide_on_current_check: bool = False, # True: stage decisions use the validation that has just finished (not the previous one)
    lr_override: float = None,             # on resume: replaces the learning rate stored in the checkpoint
):
    """Settings added for the corrected re-run. With the defaults the script behaves as before."""
    return (augment, steps_per_check, advance_after_pass, decide_on_current_check, lr_override, advance_patience,
            advance_max_checks, lr_decay_steps, lr_decay_floor)


@gin.configurable
def train_paths(
    data_path:            str = "data/jazzmus_pagecrop",
    checkpoint:           str = "../ISMIR-Jazzmus/weights/smt/smt_0.ckpt",
    weights_dir:          str = "weights/pagecrop",
    synthetic_data_path:  str = None,   # e.g. "data/jazzmus_synthetic"
    resume:               str = None,   # path to last.ckpt to resume training
    resume_stage:         int = 1,      # curriculum stage to restore when resuming
    wandb_name:           str = None,   # custom wandb run name (default: pagecrop_fold{fold}_lr{lr})
):
    """Gin-configurable paths. CLI args override gin values."""
    return data_path, checkpoint, weights_dir, synthetic_data_path, resume, resume_stage, wandb_name


# ── dynamic curriculum callback ────────────────────────────────────────────────

class DynamicDistributedSampler(torch.utils.data.Sampler):
    """Splits each epoch across GPU processes. Unlike torch's DistributedSampler it re-reads
    len(dataset) at every epoch, because the curriculum changes the dataset size at each stage."""

    def __init__(self, dataset, num_replicas: int, rank: int, seed: int = 42, shuffle: bool = True,
                 epoch_samples: int = 0):
        self.dataset, self.num_replicas, self.rank, self.seed, self.epoch = dataset, num_replicas, rank, seed, 0
        self.shuffle = shuffle
        self.epoch_samples = epoch_samples   # per process; 0 = one pass over the current stage list

    def set_epoch(self, epoch: int):
        self.epoch = epoch

    def __len__(self):
        if not self.shuffle:
            return len(range(self.rank, len(self.dataset), self.num_replicas))
        if self.epoch_samples:
            return self.epoch_samples
        return math.ceil(len(self.dataset) / self.num_replicas)

    def __iter__(self):
        n = len(self.dataset)
        if not self.shuffle:                             # validation: each page exactly once across processes
            return iter(range(self.rank, n, self.num_replicas))
        g = torch.Generator()
        g.manual_seed(self.seed + self.epoch)          # same permutation in every process
        if self.epoch_samples:                          # fixed-size epoch: successive shuffled passes over the stage list
            total = self.epoch_samples * self.num_replicas
            idx = []
            while len(idx) < total:
                idx += torch.randperm(n, generator=g).tolist()
            return iter(idx[self.rank:total:self.num_replicas])
        idx = torch.randperm(n, generator=g).tolist()
        total = math.ceil(n / self.num_replicas) * self.num_replicas
        idx += idx[: total - n]                         # pad so every process gets the same count
        return iter(idx[self.rank:total:self.num_replicas])


@gin.configurable
class DynamicCurriculumAdvancer(Callback):
    """Advances curriculum stage when val/ser drops below a threshold.

    Before the final stage:  only the *last* checkpoint is kept (no best tracking).
    At the final stage:      activates the *best* checkpoint (tracked by val/ser)
                             and applies early stopping with `final_patience`.

    Args:
        train_set:      training dataset (passed at runtime, not from gin)
        val_set:        validation dataset (passed at runtime, not from gin)
        best_ckpt:      ModelCheckpoint to activate at the final stage (passed at runtime)
        num_cl_stages:  total number of stages
        ser_threshold:  advance when val/ser < this value
        patience:       consecutive val epochs below threshold before advancing
        final_patience: val epochs without improvement before stopping at final stage
    """

    def __init__(
        self,
        train_set:      PageCropDataset,
        val_set:        PageCropDataset,
        best_ckpt:      ModelCheckpoint,
        weights_dir:    str,
        fold:           int,
        num_cl_stages:  int   = 11,
        ser_threshold:  float = 0.10,
        patience:       int   = 3,
        final_patience: int   = 15,
    ):
        self.train_set      = train_set
        self.val_set        = val_set
        self.best_ckpt      = best_ckpt
        self.weights_dir    = weights_dir
        self.fold           = fold
        self.num_cl_stages  = num_cl_stages
        self.ser_threshold  = ser_threshold
        self.patience       = patience
        self.final_patience = final_patience
        self._stage           = 1
        self._epochs_below    = 0
        self._stage_best_ser  = float("inf")   # best val/ser seen in current stage
        self._stage_best_ckpt = None           # path to best-within-stage checkpoint
        self._at_final        = False
        self._best_ser        = float("inf")
        self._no_improve      = 0
        self._clear_ser       = False          # deferred pop flag

        train_set.set_stage_direct(1)
        val_set.set_stage_direct(1)

    def _activate_final_stage(self, trainer, pl_module, val_ser):
        """Switch to best-checkpoint mode and notify."""
        self._at_final = True
        self._best_ser = val_ser   # anchor to activation epoch, not float("inf")
        self.best_ckpt.save_top_k = 1   # was 0 (disabled) → now tracks best
        pl_module.set_stage(self._stage)
        print(f"\n  ── Curriculum → FINAL stage {self._stage}  "
              f"(val/ser={val_ser:.4f} < {self.ser_threshold}) ──")
        print(f"  ── Best-val/ser checkpoint now active; early-stop patience={self.final_patience} ──")

    def _run_full_sweep(self, trainer: L.Trainer, pl_module: L.LightningModule):
        """Validate on ALL num_cl_stages val sets and log per-stage SER to WandB.

        Called once at each stage advance (patience met) before moving to the next
        stage.  Results are logged as val/sweep/ser_stageN.
        Does not affect training state, Lightning metrics, or the main val/ser metric.
        """
        from jazzmus.dataset.eval_functions import compute_poliphony_metrics

        device = pl_module.device
        current_stage = self._stage
        print(f"\n  ── Full-sweep validation (all {self.num_cl_stages} stages) ──")

        from tqdm import tqdm

        pl_module.eval()
        original_maxlen = pl_module.model.maxlen
        sweep_results = {}
        try:
            with torch.no_grad():
                stage_bar = tqdm(range(1, self.num_cl_stages + 1),
                                 desc="  Full sweep", unit="stage", leave=True)
                for k in stage_bar:
                    self.val_set.set_stage_direct(k)
                    capped_maxlen = min(original_maxlen, max(512, k * 550))
                    pl_module.model.maxlen = capped_maxlen
                    loader = DataLoader(
                        self.val_set, batch_size=1, shuffle=False, num_workers=0,
                        collate_fn=batch_preparation_img2seq,
                    )
                    pl_module.preds = []
                    pl_module.grtrs = []
                    sample_bar = tqdm(loader, desc=f"    stage {k}", unit="sample",
                                      leave=False)
                    for batch in sample_bar:
                        x, di, y, paths = batch
                        batch_on_device = (
                            x.to(device), di.to(device), y.to(device), paths
                        )
                        pl_module.predict_output(batch_on_device)
                    preds = pl_module.preds[:]
                    grtrs = pl_module.grtrs[:]
                    _, ser, _ = compute_poliphony_metrics(preds, grtrs)
                    ser = min(ser, 100.0)
                    sweep_results[k] = ser
                    stage_bar.write(f"    stage={k}  val/ser={ser:.2f}%  ({len(preds)} samples)")
                    print(f"    stage={k}  val/ser={ser:.2f}%  ({len(preds)} samples)")
        finally:
            # Always restore original stage, maxlen, preds/grtrs, and train mode
            self.val_set.set_stage_direct(current_stage)
            pl_module.model.maxlen = original_maxlen
            pl_module.preds = []
            pl_module.grtrs = []
            pl_module.train()

        # Log all stages to WandB in one call
        if trainer.logger is not None:
            trainer.logger.experiment.log(
                {f"val/sweep/ser_stage{k}": v for k, v in sweep_results.items()}
                | {"trainer/global_step": trainer.global_step}
            )
        print(f"  ── Full-sweep done ──\n")

    def on_train_epoch_start(self, trainer: L.Trainer, pl_module: L.LightningModule):
        if self._clear_ser:
            trainer.callback_metrics.pop("val/ser", None)
            self._clear_ser = False

    # settings of the corrected re-run (assigned after construction; defaults = old behaviour)
    advance_after_pass = 0
    advance_patience = 0
    advance_max_checks = 0
    _since_pass = 0
    decide_on_current_check = False
    steps_per_check = 0
    lr_override = None
    lr_decay_steps = 0
    lr_decay_floor = 0.1

    def on_train_start(self, trainer: L.Trainer, pl_module: L.LightningModule):
        pl_module.set_stage(self._stage)
        pl_module.set_stage_calculator(lambda epoch: self._stage)
        if self.lr_override:
            for opt in trainer.optimizers:
                for group in opt.param_groups:
                    group["lr"] = self.lr_override
                    group["initial_lr"] = self.lr_override
            for cfg in trainer.lr_scheduler_configs:
                cfg.scheduler.base_lrs = [self.lr_override for _ in cfg.scheduler.base_lrs]
            print(f"  Learning rate set to {self.lr_override:g} (replaces the value stored in the checkpoint)")
        if self.lr_decay_steps and trainer.lr_scheduler_configs:
            # cosine decay from the current rate to lr_decay_floor x that rate over lr_decay_steps optimizer steps,
            # counted from the step at which the decay was first switched on (kept in a small file, so that a later
            # restart continues the same curve instead of starting it again)
            marker = Path(self.weights_dir) / "lr_decay_start_step.txt"
            if marker.exists():
                start = int(marker.read_text().strip())
            else:
                start = int(trainer.global_step)
                if trainer.is_global_zero:
                    marker.write_text(str(start))
            total, floor = int(self.lr_decay_steps), float(self.lr_decay_floor)
            def _decay(step, _start=start, _total=total, _floor=floor):
                t = min(max(step - _start, 0), _total) / _total
                return _floor + (1.0 - _floor) * 0.5 * (1.0 + math.cos(math.pi * t))
            for cfg in trainer.lr_scheduler_configs:
                sch = cfg.scheduler
                sch.lr_lambdas = [_decay for _ in sch.lr_lambdas]
                for group, base in zip(sch.optimizer.param_groups, sch.base_lrs):
                    group["lr"] = base * _decay(sch.last_epoch)
            print(f"  Learning-rate decay on: cosine from step {start} over {total} steps down to {floor:g} x the starting rate")

    def on_validation_epoch_start(self, trainer: L.Trainer, pl_module: L.LightningModule):
        self.val_set.set_stage_direct(self._stage)   # re-assert so persistent workers see current stage
        print(f"  [Val] epoch={trainer.current_epoch}  stage={self._stage}  "
              f"val_set_size={len(self.val_set)}")

    def _check_replicas(self, trainer, pl_module):
        """Multi-GPU only: raise if the model copies on different GPUs are not identical."""
        if trainer.world_size <= 1:
            return
        with torch.no_grad():
            ps = [p.detach().double() for p in pl_module.parameters()]
            local = torch.stack([torch.stack([p.sum() for p in ps]).sum(),
                                 torch.stack([p.abs().sum() for p in ps]).sum()])
        allv = pl_module.all_gather(local)               # [world_size, 2]
        spread = (allv.max(dim=0).values - allv.min(dim=0).values).abs().max().item()
        scale = allv.abs().max().item()
        if spread > 1e-9 * max(scale, 1.0):
            raise RuntimeError(f"[DDP] model copies differ across GPUs: {allv.tolist()}")
        if trainer.is_global_zero:
            print(f"  [DDP] {trainer.world_size} model copies identical (checksum spread {spread:.2e})")

    def on_validation_epoch_end(self, trainer: L.Trainer, pl_module: L.LightningModule):
        self._check_replicas(trainer, pl_module)
        if not self.decide_on_current_check:
            self._decide(trainer, pl_module)      # old behaviour: sees the PREVIOUS validation's score

    def on_validation_end(self, trainer: L.Trainer, pl_module: L.LightningModule):
        # by now the score of the validation that has just finished is in callback_metrics
        if self.decide_on_current_check and not trainer.sanity_checking:
            self._decide(trainer, pl_module)

    def _decide(self, trainer: L.Trainer, pl_module: L.LightningModule):
        val_ser = trainer.callback_metrics.get("val/ser")
        if val_ser is None:
            return
        val_ser = float(val_ser)

        # ── final-stage early stopping ────────────────────────────────────────
        if self._at_final:
            # keep every final-stage validation checkpoint; the final model is chosen afterwards on validation pages
            trainer.save_checkpoint(str(Path(self.weights_dir) / f"final_epoch{trainer.current_epoch:05d}.ckpt"))
            if val_ser < self._best_ser:
                self._best_ser   = val_ser
                self._no_improve = 0
            else:
                self._no_improve += 1
                print(f"  [EarlyStop] No improvement for {self._no_improve}/{self.final_patience} "
                      f"val epochs (best val/ser={self._best_ser:.4f})")
                if self._no_improve >= self.final_patience:
                    print(f"  ── Early stopping triggered at final stage ──")
                    self._run_full_sweep(trainer, pl_module)
                    trainer.should_stop = True
            lr_now = trainer.optimizers[0].param_groups[0]["lr"] if trainer.optimizers else float("nan")
            print(f"  [Final] epoch={trainer.current_epoch}  val/ser={val_ser:.2f}  best={self._best_ser:.2f}  "
                  f"step={trainer.global_step}  lr={lr_now:.2e}")
            if self._best_ser >= self.ser_threshold and self._no_improve >= 10:
                print(f"  ── STOP: final-stage best val/ser={self._best_ser:.2f} stayed at or above "
                      f"{self.ser_threshold:.2f} for {self._no_improve} validations without improving ──")
                trainer.should_stop = True
            return

        # ── pre-final: check whether to advance stage ─────────────────────────
        # Increment patience counter only when below threshold AND no longer improving.
        # If val/ser is still dropping, reset counter — keep training.
        # stop rule: the stage cannot get under the threshold
        if val_ser < getattr(self, "_stage_min", float("inf")):
            self._stage_min, self._stage_stall = val_ser, 0
        else:
            self._stage_stall = getattr(self, "_stage_stall", 0) + 1
        if self._stage_min >= self.ser_threshold and self._stage_stall >= 10:
            print(f"  ── STOP: stage {self._stage} best val/ser={self._stage_min:.2f} stayed at or above "
                  f"{self.ser_threshold:.2f} for {self._stage_stall} validations without improving ──")
            trainer.should_stop = True
            return
        if self.advance_patience > 0:
            # corrected re-run, rule chosen by the author: the stage ends after `advance_patience` consecutive checks
            # without a new best, counted only once the stage's best check is under the threshold (so a stage that is
            # still improving keeps training). A check above the threshold is just a check without improvement: it does
            # not restart the count. `advance_max_checks` bounds the stage length after its first check under the threshold.
            best_is_current = val_ser < self._stage_best_ser
            if best_is_current:
                self._stage_best_ser = val_ser
                self._epochs_below = 0
                self._stage_best_ckpt = str(
                    Path(self.weights_dir) / f"pagecrop_fold{self.fold}_stage{self._stage}_best.ckpt"
                )
                trainer.save_checkpoint(self._stage_best_ckpt)
            elif self._stage_best_ser < self.ser_threshold:
                self._epochs_below += 1
            passed = self._stage_best_ser < self.ser_threshold
            if passed:
                self._since_pass += 1
            need = self.advance_patience
            capped = self.advance_max_checks > 0 and self._since_pass >= self.advance_max_checks
            advance_now = passed and (self._epochs_below >= need or capped)
        elif self.advance_after_pass > 0:
            # corrected re-run: keep the weights of the best check of the stage; the stage ends a fixed number of
            # checks after (and including) its first check under the threshold. A later check above the threshold
            # does not restart the count; the stop rule above is unchanged.
            best_is_current = val_ser < self._stage_best_ser
            if best_is_current:
                self._stage_best_ser = val_ser
                self._stage_best_ckpt = str(
                    Path(self.weights_dir) / f"pagecrop_fold{self.fold}_stage{self._stage}_best.ckpt"
                )
                trainer.save_checkpoint(self._stage_best_ckpt)
            if val_ser < self.ser_threshold or self._epochs_below > 0:
                self._epochs_below += 1
            need = self.advance_after_pass
            advance_now = self._epochs_below >= need
        else:
            if val_ser < self.ser_threshold:
                if val_ser < self._stage_best_ser:
                    self._stage_best_ser = val_ser
                    self._epochs_below = 0   # still improving — reset
                    # Save best-within-stage checkpoint (overwrite on each new best)
                    self._stage_best_ckpt = str(
                        Path(self.weights_dir) / f"pagecrop_fold{self.fold}_stage{self._stage}_best.ckpt"
                    )
                    trainer.save_checkpoint(self._stage_best_ckpt)
                else:
                    self._epochs_below += 1  # below threshold but plateaued
            else:
                self._epochs_below = 0
            need = self.patience
            best_is_current = False
            advance_now = self._epochs_below >= need

        lr_now = trainer.optimizers[0].param_groups[0]["lr"] if trainer.optimizers else float("nan")
        print(f"  [Curriculum] stage={self._stage}/{self.num_cl_stages}  "
              f"val/ser={val_ser:.2f}  threshold={self.ser_threshold:.2f}  "
              f"best={self._stage_best_ser:.2f}  below={self._epochs_below}/{need}  "
              f"step={trainer.global_step}  lr={lr_now:.2e}"
              + (f"  since_pass={self._since_pass}/{self.advance_max_checks}" if self.advance_patience > 0 else ""))

        if advance_now:
            # Restore best-within-stage weights, save as stage checkpoint, delete temp best file
            stage_path = (Path(self.weights_dir)
                          / f"pagecrop_fold{self.fold}_stage{self._stage}.ckpt")
            if best_is_current:
                # the check that ends the stage is its best one: every process already holds these weights
                trainer.strategy.barrier("stage_best_current")
                trainer.save_checkpoint(str(stage_path))
                if trainer.is_global_zero and self._stage_best_ckpt:
                    Path(self._stage_best_ckpt).unlink(missing_ok=True)
            elif self._stage_best_ckpt and Path(self._stage_best_ckpt).exists():
                trainer.strategy.barrier("stage_best_saved")     # the file was written at an earlier check
                ckpt = torch.load(self._stage_best_ckpt, map_location=pl_module.device)
                pl_module.load_state_dict(ckpt["state_dict"])
                trainer.strategy.barrier("stage_best_restore")   # all processes restored before the file goes
                trainer.save_checkpoint(str(stage_path))
                if trainer.is_global_zero:
                    Path(self._stage_best_ckpt).unlink(missing_ok=True)
            else:
                trainer.save_checkpoint(str(stage_path))
            print(f"  ── Stage {self._stage} checkpoint saved: {stage_path.name} "
                  f"(best val/ser={self._stage_best_ser:.2f}) ──")

            # Full validation sweep disabled to save time

            self._stage = min(self._stage + 1, self.num_cl_stages)
            self._epochs_below = 0
            self._since_pass = 0
            self._stage_best_ser = float("inf")
            self._stage_best_ckpt = None
            self._stage_min, self._stage_stall = float("inf"), 0
            self.train_set.set_stage_direct(self._stage)
            self.val_set.set_stage_direct(self._stage)

            # Defer clearing stale val/ser to next train epoch start,
            # so ModelCheckpoint can still read it on this epoch.
            self._clear_ser = True
            trainer.callback_metrics.pop("val/loss", None)

            # Force Lightning to update epoch size for the new stage
            # (includes replay samples, so epoch size grows with each stage)
            new_len = len(self.train_set)
            if self.steps_per_check:
                print(f"  Stage list now {new_len} samples; a check stays {self.steps_per_check} steps")
            else:
                batch_size = trainer.train_dataloader.batch_size
                per_rank = math.ceil(new_len / max(1, trainer.world_size))
                trainer.fit_loop.max_batches = (per_rank + batch_size - 1) // batch_size
                print(f"  Updated epoch size: {new_len} samples, {trainer.fit_loop.max_batches} steps")

            if self._stage >= self.num_cl_stages:
                self._activate_final_stage(trainer, pl_module, val_ser)
            else:
                pl_module.set_stage(self._stage)
                print(f"\n  ── Curriculum → stage {self._stage}  "
                      f"(val/ser={val_ser:.4f} < {self.ser_threshold}) ──")


# ── token layers of the initial checkpoint ─────────────────────────────────────

def transfer_token_layers(model, checkpoint_path, w2i):
    """Copy the decoder's embedding rows and output-layer rows from `checkpoint_path` BY TOKEN NAME.

    load_from_checkpoint() matches tensors by name and shape only. A staff-level checkpoint has its
    own vocabulary order, and an embedding table with the 20578 rows of the pretrained SMT of which
    only the rows indexed by its own vocabulary are in use. Without this function a fresh start
    therefore drops the embedding (wrong shape → random) and keeps the output layer row for row,
    i.e. attached to the wrong tokens.

    Tokens in both vocabularies: embedding row, output weight row and output bias of the checkpoint.
    Tokens the checkpoint does not know (e.g. <linebreak>): output row and bias = mean over the
    checkpoint's vocabulary, so the new logit equals the mean logit (never the arg-max before
    training, never far below the others); embedding row drawn from a normal distribution with the
    per-dimension mean and standard deviation of the checkpoint's rows, from a private fixed-seed
    generator (identical in every DDP process).
    Returns (shared, new, dropped) token lists.
    """
    src = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    old_w2i = src["hyper_parameters"]["w2i"]            # the checkpoint's OWN vocabulary
    old_emb = src["state_dict"]["model.decoder.embedding.weight"].float()   # (>= old vocab, d_model)
    old_w   = src["state_dict"]["model.decoder.out_layer.weight"].float()   # (old vocab, d_model, 1)
    old_b   = src["state_dict"]["model.decoder.out_layer.bias"].float()     # (old vocab,)
    del src

    dec = model.model.decoder
    emb, w, b = dec.embedding.weight, dec.out_layer.weight, dec.out_layer.bias
    assert sorted(w2i.values()) == list(range(len(w2i))), "vocabulary indices must be 0..V-1"
    assert emb.shape[0] == w.shape[0] == b.shape[0] == len(w2i), "model token layers do not match the vocabulary"
    assert emb.shape[1] == old_emb.shape[1] and tuple(w.shape[1:]) == tuple(old_w.shape[1:]), "d_model differs"
    assert max(old_w2i.values()) < min(old_emb.shape[0], old_w.shape[0], old_b.shape[0])

    shared  = [t for t in w2i if t in old_w2i]
    new     = [t for t in w2i if t not in old_w2i]
    dropped = [t for t in old_w2i if t not in w2i]
    dst  = torch.tensor([w2i[t] for t in shared], dtype=torch.long)
    srci = torch.tensor([old_w2i[t] for t in shared], dtype=torch.long)
    used = torch.tensor(sorted(old_w2i.values()), dtype=torch.long)   # rows the checkpoint really used
    gen  = torch.Generator().manual_seed(42)
    with torch.no_grad():
        emb[dst.to(emb.device)] = old_emb[srci].to(emb)
        w[dst.to(w.device)]     = old_w[srci].to(w)
        b[dst.to(b.device)]     = old_b[srci].to(b)
        for t in new:
            j = w2i[t]
            noise  = torch.randn(old_emb.shape[1], generator=gen)
            emb[j] = (old_emb[used].mean(0) + old_emb[used].std(0) * noise).to(emb)
            w[j]   = old_w[used].mean(0).to(w)
            b[j]   = old_b[used].mean().to(b)
        ok = (torch.equal(emb[dst.to(emb.device)].cpu(), old_emb[srci])
              and torch.equal(w[dst.to(w.device)].cpu(), old_w[srci])
              and torch.equal(b[dst.to(b.device)].cpu(), old_b[srci]))
    if not ok:
        raise RuntimeError("token-layer transfer failed: rows differ from the checkpoint's")
    print(f"  Token layers copied by name from the checkpoint: {len(shared)} tokens "
          f"(embedding rows {tuple(old_emb.shape)} → {tuple(emb.shape)}, output rows {old_w.shape[0]} → {w.shape[0]})")
    print(f"  New tokens (output = mean row, embedding = matched normal): {new}")
    print(f"  Checkpoint-only tokens (not carried over): {dropped}")
    return shared, new, dropped


# ── main training function ─────────────────────────────────────────────────────

def train(
    config: str,
    fold: int = 0,
    epochs: int = 10000,
    accumulate_grad_batches: int = None,   # read from gin; CLI overrides
    batch_size: int = None,                # read from gin; CLI overrides
    num_workers: int = None,               # read from gin; CLI overrides
    lr: float = None,                      # read from gin; CLI overrides
    data_path: str = None,                 # read from gin; CLI overrides
    checkpoint: str = None,                # read from gin; CLI overrides
    weights_dir: str = None,               # read from gin; CLI overrides
    resume: str = None,                    # path to last.ckpt to resume training
    resume_stage: int = 1,                 # curriculum stage to restore when resuming
    debug: bool = False,
    cpu_test: bool = False,   # skip image scan, use tiny model dims, fast_dev_run on CPU
):
    torch.set_float32_matmul_precision("high")
    gc.collect()
    torch.cuda.empty_cache()
    seed_everything(seed=42, workers=True)

    gin.parse_config_file(config)

    # Resolve all params: gin config is the default, CLI arg overrides
    gin_lr, gin_accum, gin_bs, gin_val_bs, gin_nw, gin_val_freq          = train_hparams()
    gin_data, gin_ckpt, gin_wts, gin_synthetic, gin_resume, gin_resume_s, gin_wandb_name = train_paths()
    if lr is None:
        lr = gin_lr
    if accumulate_grad_batches is None:
        accumulate_grad_batches = gin_accum
    if batch_size is None:
        batch_size = gin_bs
    if num_workers is None:
        num_workers = gin_nw
    if data_path is None:
        data_path = gin_data
    if checkpoint is None:
        checkpoint = gin_ckpt
    if weights_dir is None:
        weights_dir = gin_wts
    if resume is None:
        resume = gin_resume            # None = fresh start
    if resume_stage == 1:
        resume_stage = gin_resume_s    # CLI default 1 → use gin value
    synthetic_data_path       = gin_synthetic   # None = no synthetic data
    (x_augment, x_steps_per_check, x_advance_after_pass, x_decide_current, x_lr_override,
     x_advance_patience, x_advance_max_checks, x_lr_decay_steps, x_lr_decay_floor) = run_extras()
    val_batch_size            = gin_val_bs
    check_val_every_n_epoch   = gin_val_freq

    for folder in (weights_dir, "logs", "vocab"):
        os.makedirs(folder, exist_ok=True)

    print("PAGE-CROP CURRICULUM TRAINING")
    print(f"  Config      : {config}")
    print(f"  Checkpoint  : {checkpoint}")
    print(f"  Data path   : {data_path}")
    print(f"  Weights dir : {weights_dir}")
    print(f"  Fold        : {fold}")
    print(f"  LR          : {lr}")
    print(f"  Batch size  : {batch_size}  (effective: {batch_size * accumulate_grad_batches})")
    print(f"  Accum grad  : {accumulate_grad_batches}")
    print(f"  Num workers : {num_workers}")
    print(f"  Extras      : augment={x_augment}  steps_per_check={x_steps_per_check}  "
          f"advance_after_pass={x_advance_after_pass}  advance_patience={x_advance_patience}  "
          f"advance_max_checks={x_advance_max_checks}  decide_on_current_check={x_decide_current}  "
          f"lr_override={x_lr_override}  lr_decay_steps={x_lr_decay_steps}  lr_decay_floor={x_lr_decay_floor}")

    # ── datasets ───────────────────────────────────────────────────────────────
    train_set = PageCropDataset(data_path=data_path, split="train", fold=fold, augment=bool(x_augment),
                                synthetic_data_path=synthetic_data_path)
    val_set   = PageCropDataset(data_path=data_path, split="val",   fold=fold, augment=False)
    test_set  = PageCropDataset(data_path=data_path, split="test",  fold=fold, augment=False)

    # Build or load vocabulary
    if resume is not None:
        # When resuming, use vocab from the resume checkpoint to guarantee consistency
        import torch as _torch
        _ckpt = _torch.load(resume, map_location="cpu", weights_only=False)
        w2i = _ckpt["hyper_parameters"]["w2i"]
        i2w = _ckpt["hyper_parameters"]["i2w"]
        del _ckpt
        print(f"  Vocab loaded from resume checkpoint ({len(w2i)} tokens)")
    else:
        w2i, i2w = check_and_retrieveVocabulary(
            [train_set.get_gt(), val_set.get_gt(), test_set.get_gt()],
            "vocab",
            "vocab_cl",
        )
    train_set.set_dictionaries(w2i, i2w)
    val_set.set_dictionaries(w2i, i2w)
    test_set.set_dictionaries(w2i, i2w)

    print(f"\n  Train samples : {len(train_set.samples)}")
    print(f"  Val samples   : {len(val_set.samples)}")
    print(f"  Test samples  : {len(test_set.samples)}")
    print(f"  Vocab size    : {train_set.vocab_size()}")

    # ── model sizing ───────────────────────────────────────────────────────────
    if cpu_test:
        # Small fixed dims so torchinfo.summary fits in CPU RAM
        max_height, max_width, max_len = 256, 512, 512
        print(f"\n[cpu_test] Skipping image scan — using fixed dims {max_height}×{max_width}, seqlen {max_len}")
    else:
        print("\nComputing max H×W across train split (scanning images)…")
        train_h, train_w = train_set.get_max_hw()
        val_h,   val_w   = val_set.get_max_hw()
        max_height = max(train_h, val_h)
        max_width  = max(train_w, val_w)
        max_len = int(max(
            train_set.get_max_seqlen(),
            val_set.get_max_seqlen(),
        ) * 1.1)   # 10 % headroom
        print(f"  Max H×W    : {max_height} × {max_width}")
    print(f"  Max seqlen : {max_len} (with 10 % buffer)")

    # ── load checkpoint ────────────────────────────────────────────────────────
    print(f"\nLoading checkpoint: {checkpoint}")
    model = CurriculumSMTTrainer.load_from_checkpoint(
        checkpoint,
        maxh=int(max_height),
        maxw=int(max_width),
        maxlen=int(max_len),
        out_categories=train_set.vocab_size(),
        padding_token=w2i["<pad>"],
        in_channels=1,
        w2i=w2i,
        i2w=i2w,
        lr=lr,
        fold=fold,
        load_pretrained=False,   # weights come from ckpt, not HuggingFace
        strict=False,
    )

    # Token layers (embedding table + output layer) are indexed by the vocabulary, and the
    # checkpoint's vocabulary has its own order, so they are copied BY TOKEN NAME.
    # Not on resume: trainer.fit(ckpt_path=resume) restores every tensor from the resume
    # checkpoint, whose own vocabulary is the one in use (see above).
    if resume is None:
        transfer_token_layers(model, checkpoint, w2i)

    # ── dataloaders ────────────────────────────────────────────────────────────
    # Train: persistent_workers=True so workers stay alive across epochs.
    # Stage updates propagate via a shared-memory tensor (_shared_stage).
    # Val: persistent_workers=False so workers are respawned fresh each val run,
    # guaranteeing they pick up the correct stage. Val runs infrequently
    # (check_val_every_n_epoch=10) so the respawn cost is negligible.
    n_gpus = 0 if cpu_test else torch.cuda.device_count()
    ddp_mode = n_gpus > 1
    train_sampler = None
    _rank = int(os.environ.get("LOCAL_RANK", "0")) if ddp_mode else 0
    if ddp_mode or x_steps_per_check:
        train_sampler = DynamicDistributedSampler(train_set, num_replicas=max(1, n_gpus), rank=_rank, seed=42,
                                                  epoch_samples=int(x_steps_per_check) * batch_size)
    if ddp_mode:
        print(f"  [DDP] {n_gpus} GPUs; this process is rank {_rank}; per-GPU batch {batch_size} "
              f"(effective {batch_size * n_gpus})")
    train_loader = DataLoader(
        train_set,
        batch_size=batch_size,
        num_workers=num_workers,
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        collate_fn=batch_preparation_img2seq,
        persistent_workers=(num_workers > 0),
    )
    val_sampler = None
    if ddp_mode:
        val_sampler = DynamicDistributedSampler(val_set, num_replicas=n_gpus, rank=_rank, shuffle=False)
    val_loader = DataLoader(
        val_set,
        batch_size=val_batch_size,
        num_workers=(4 if ddp_mode else num_workers),
        sampler=val_sampler,
        collate_fn=batch_preparation_img2seq,
        persistent_workers=(num_workers > 0),
    )
    test_loader = DataLoader(
        test_set,
        batch_size=val_batch_size,
        num_workers=num_workers,
        collate_fn=batch_preparation_img2seq,
        persistent_workers=(num_workers > 0),
    )

    # ── callbacks ──────────────────────────────────────────────────────────────
    final_patience = gin.query_parameter("DynamicCurriculumAdvancer.final_patience")
    num_cl_stages  = gin.query_parameter("DynamicCurriculumAdvancer.num_cl_stages")

    # last_ckpt: always saves the most recent checkpoint (for training continuity).
    # save_top_k=0 means no "best" tracking — only last.ckpt is written.
    last_ckpt = ModelCheckpoint(
        dirpath=weights_dir,
        filename=f"pagecrop_fold{fold}_last",
        monitor=None,
        save_top_k=0,
        save_last=True,
        verbose=False,
        save_on_train_epoch_end=True,   # save at epoch end so resume doesn't warn about incomplete epoch
    )

    # best_ckpt: starts disabled (save_top_k=0).
    # DynamicCurriculumAdvancer sets save_top_k=1 when the final stage is reached.
    best_ckpt = ModelCheckpoint(
        dirpath=weights_dir,
        filename=f"pagecrop_fold{fold}_best",
        monitor="val/ser",
        mode="min",
        save_top_k=0,           # disabled until final stage
        save_last=False,
        verbose=True,
        save_on_train_epoch_end=False,
    )

    curriculum_cb = DynamicCurriculumAdvancer(
        train_set=train_set,
        val_set=val_set,
        best_ckpt=best_ckpt,
        weights_dir=weights_dir,
        fold=fold,
        final_patience=final_patience,
    )
    curriculum_cb.advance_after_pass      = int(x_advance_after_pass)
    curriculum_cb.advance_patience        = int(x_advance_patience)
    curriculum_cb.advance_max_checks      = int(x_advance_max_checks)
    curriculum_cb.decide_on_current_check = bool(x_decide_current)
    curriculum_cb.steps_per_check         = int(x_steps_per_check)
    curriculum_cb.lr_override             = (float(x_lr_override) if (x_lr_override and resume is not None) else None)
    curriculum_cb.lr_decay_steps          = (int(x_lr_decay_steps) if resume is not None else 0)
    curriculum_cb.lr_decay_floor          = float(x_lr_decay_floor)

    print(f"\n  resume={resume}  resume_stage={resume_stage}")
    if resume is not None:
        # Restore curriculum stage (callback state is not saved in the checkpoint)
        curriculum_cb._stage = resume_stage
        train_set.set_stage_direct(resume_stage)
        val_set.set_stage_direct(resume_stage)
        print(f"  train _shared_stage={int(train_set._shared_stage[0])}  val _shared_stage={int(val_set._shared_stage[0])}")
        print(f"  Resuming from: {resume}  (curriculum stage={resume_stage})")
        if resume_stage >= curriculum_cb.num_cl_stages:
            # Already at final stage — skip pre-final advancement logic entirely
            curriculum_cb._at_final = True
            best_ckpt.save_top_k = 1
            print(f"  Resumed at final stage {resume_stage} — early-stop patience={curriculum_cb.final_patience}")

    lr_monitor = LearningRateMonitor(logging_interval="step")

    # ── logger ─────────────────────────────────────────────────────────────────
    wandb_logger = WandbLogger(
        project="fullpage-jazz-omr",
        name=gin_wandb_name or f"pagecrop_fold{fold}_lr{lr}",
        group="pagecrop_curriculum",
        log_model=False,
        save_dir="logs",
    )

    # ── trainer ────────────────────────────────────────────────────────────────
    trainer = Trainer(
        logger=wandb_logger,
        # curriculum_cb MUST come before best_ckpt so that when curriculum_cb
        # flips best_ckpt.save_top_k=1 at the final stage, best_ckpt still runs
        # and saves the model for that same val epoch.
        callbacks=[last_ckpt, curriculum_cb, best_ckpt, lr_monitor],
        max_epochs=epochs,
        precision="32" if cpu_test else "bf16-mixed",
        accelerator="cpu" if cpu_test else "auto",
        accumulate_grad_batches=1 if cpu_test else accumulate_grad_batches,
        fast_dev_run=True if cpu_test else debug,
        check_val_every_n_epoch=1 if cpu_test else check_val_every_n_epoch,
        log_every_n_steps=5,
        deterministic=False,
        strategy=("ddp_find_unused_parameters_true" if ddp_mode else "auto"),
        num_sanity_val_steps=int(os.environ.get("SANITY_VAL_STEPS", "2")),
        use_distributed_sampler=(not ddp_mode),
    )

    trainer.fit(
        model=model,
        train_dataloaders=train_loader,
        val_dataloaders=val_loader,
        ckpt_path=resume,   # None = fresh start; path = resume from checkpoint
    )

    # ── test with best checkpoint (or last if final stage was never reached) ───
    test_ckpt_path = best_ckpt.best_model_path or last_ckpt.last_model_path
    print(f"\nTesting with checkpoint: {test_ckpt_path}")
    best_model = CurriculumSMTTrainer.load_from_checkpoint(
        test_ckpt_path,
        load_pretrained=False,
        strict=False,
    )
    # Use vocab from the test checkpoint (guaranteed match)
    test_w2i = best_model.model.w2i
    test_i2w = best_model.model.i2w
    test_set.set_dictionaries(test_w2i, test_i2w)
    test_set.set_stage_direct(num_cl_stages)
    best_model.freeze()
    best_model.eval()
    trainer.test(best_model, dataloaders=test_loader)


if __name__ == "__main__":
    fire.Fire(train)
