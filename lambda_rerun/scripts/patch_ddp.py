"""Create a multi-GPU capable copy of the training code (run inside the copied directory).
Single-GPU behaviour is unchanged. Each edit is an exact, asserted replacement."""
import re
from pathlib import Path

def sub(path, old, new, count=1):
    p = Path(path); s = p.read_text()
    assert s.count(old) == count, f"{path}: expected {count} occurrence(s) of {old[:60]!r}, found {s.count(old)}"
    p.write_text(s.replace(old, new))

T = "train.py"
# 1. imports + a sampler that re-reads the dataset length every epoch (the eligible set grows per stage)
sub(T, "import gc\nimport os\nimport sys\n", "import gc\nimport math\nimport os\nimport sys\n")
sub(T, "class DynamicCurriculumAdvancer(Callback):", '''class DynamicDistributedSampler(torch.utils.data.Sampler):
    """Splits each epoch across GPU processes. Unlike torch's DistributedSampler it re-reads
    len(dataset) at every epoch, because the curriculum changes the dataset size at each stage."""

    def __init__(self, dataset, num_replicas: int, rank: int, seed: int = 42):
        self.dataset, self.num_replicas, self.rank, self.seed, self.epoch = dataset, num_replicas, rank, seed, 0

    def set_epoch(self, epoch: int):
        self.epoch = epoch

    def __len__(self):
        return math.ceil(len(self.dataset) / self.num_replicas)

    def __iter__(self):
        n = len(self.dataset)
        g = torch.Generator()
        g.manual_seed(self.seed + self.epoch)          # same permutation in every process
        idx = torch.randperm(n, generator=g).tolist()
        total = math.ceil(n / self.num_replicas) * self.num_replicas
        idx += idx[: total - n]                         # pad so every process gets the same count
        return iter(idx[self.rank:total:self.num_replicas])


class DynamicCurriculumAdvancer(Callback):''')

# 2. guard: all GPU processes must hold identical weights (silent drift would invalidate the run)
sub(T, '''    def on_validation_epoch_end(self, trainer: L.Trainer, pl_module: L.LightningModule):
        val_ser = trainer.callback_metrics.get("val/ser")''', '''    def _check_replicas(self, trainer, pl_module):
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
        val_ser = trainer.callback_metrics.get("val/ser")''')

# 3. stage advance: every process restores the best weights before the file is removed
sub(T, '''                pl_module.load_state_dict(ckpt["state_dict"])
                trainer.save_checkpoint(str(stage_path))
                Path(self._stage_best_ckpt).unlink()''', '''                pl_module.load_state_dict(ckpt["state_dict"])
                trainer.strategy.barrier("stage_best_restore")   # all processes restored before the file goes
                trainer.save_checkpoint(str(stage_path))
                if trainer.is_global_zero:
                    Path(self._stage_best_ckpt).unlink(missing_ok=True)''')

# 4. epoch size after a stage change is per process
sub(T, "            trainer.fit_loop.max_batches = (new_len + batch_size - 1) // batch_size",
       "            per_rank = math.ceil(new_len / max(1, trainer.world_size))\n"
       "            trainer.fit_loop.max_batches = (per_rank + batch_size - 1) // batch_size")

# 5. train loader: per-process share of each epoch when several GPUs are visible
sub(T, '''    train_loader = DataLoader(
        train_set,
        batch_size=batch_size,
        num_workers=num_workers,
        shuffle=True,
        collate_fn=batch_preparation_img2seq,''', '''    n_gpus = 0 if cpu_test else torch.cuda.device_count()
    ddp_mode = n_gpus > 1
    train_sampler = None
    if ddp_mode:
        _rank = int(os.environ.get("LOCAL_RANK", "0"))
        train_sampler = DynamicDistributedSampler(train_set, num_replicas=n_gpus, rank=_rank, seed=42)
        print(f"  [DDP] {n_gpus} GPUs; this process is rank {_rank}; per-GPU batch {batch_size} "
              f"(effective {batch_size * n_gpus})")
    train_loader = DataLoader(
        train_set,
        batch_size=batch_size,
        num_workers=num_workers,
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        collate_fn=batch_preparation_img2seq,''')

# 6. trainer: DDP when several GPUs are visible; validation runs in full on every process
sub(T, '''        log_every_n_steps=5,
        deterministic=False,
    )''', '''        log_every_n_steps=5,
        deterministic=False,
        strategy=("ddp_find_unused_parameters_true" if ddp_mode else "auto"),
        use_distributed_sampler=(not ddp_mode),
    )''')

# 7. validation metrics: identical on every process (mean of per-process values; each process scores all pages)
S = "jazzmus/smt_trainer.py"
s = Path(S).read_text()
block = s[s.index("    def compute_log_metrics"):s.index("    def on_validation_epoch_end")]
assert block.count("on_epoch=True,") == 3, block.count("on_epoch=True,")
Path(S).write_text(s.replace(block, block.replace("on_epoch=True,", "on_epoch=True,\n            sync_dist=True,")))
print("patched train.py and jazzmus/smt_trainer.py")
