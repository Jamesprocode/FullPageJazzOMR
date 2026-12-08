"""Multi-GPU validation: give each GPU process its share of the validation pages and combine all outputs
before the metrics are computed, so validation is about N times faster and the metrics are still computed
on every page by the unchanged metric code. Run inside the code copy."""
from pathlib import Path

def sub(path, old, new, count=1):
    p = Path(path); s = p.read_text()
    assert s.count(old) == count, f"{path}: expected {count} of {old[:50]!r}, found {s.count(old)}"
    p.write_text(s.replace(old, new))

T = "train.py"
# sampler: optional no-shuffle mode that hands out every index exactly once (no padding)
sub(T, "    def __init__(self, dataset, num_replicas: int, rank: int, seed: int = 42):\n"
       "        self.dataset, self.num_replicas, self.rank, self.seed, self.epoch = dataset, num_replicas, rank, seed, 0\n",
       "    def __init__(self, dataset, num_replicas: int, rank: int, seed: int = 42, shuffle: bool = True):\n"
       "        self.dataset, self.num_replicas, self.rank, self.seed, self.epoch = dataset, num_replicas, rank, seed, 0\n"
       "        self.shuffle = shuffle\n")
sub(T, "    def __len__(self):\n        return math.ceil(len(self.dataset) / self.num_replicas)\n",
       "    def __len__(self):\n"
       "        if not self.shuffle:\n"
       "            return len(range(self.rank, len(self.dataset), self.num_replicas))\n"
       "        return math.ceil(len(self.dataset) / self.num_replicas)\n")
sub(T, "        n = len(self.dataset)\n        g = torch.Generator()\n",
       "        n = len(self.dataset)\n"
       "        if not self.shuffle:                             # validation: each page exactly once across processes\n"
       "            return iter(range(self.rank, n, self.num_replicas))\n"
       "        g = torch.Generator()\n")
sub(T, '''    val_loader = DataLoader(
        val_set,
        batch_size=val_batch_size,
        num_workers=num_workers,
        collate_fn=batch_preparation_img2seq,''', '''    val_sampler = None
    if ddp_mode:
        val_sampler = DynamicDistributedSampler(val_set, num_replicas=n_gpus, rank=_rank, shuffle=False)
    val_loader = DataLoader(
        val_set,
        batch_size=val_batch_size,
        num_workers=(4 if ddp_mode else num_workers),
        sampler=val_sampler,
        collate_fn=batch_preparation_img2seq,''')
sub(T, '''        strategy=("ddp_find_unused_parameters_true" if ddp_mode else "auto"),''',
       '''        strategy=("ddp_find_unused_parameters_true" if ddp_mode else "auto"),
        num_sanity_val_steps=int(os.environ.get("SANITY_VAL_STEPS", "2")),''')

C = "jazzmus/curriculum/trainer.py"
sub(C, '''    def on_validation_epoch_end(self):
        # Guard: Lightning 2.x can call this hook twice (before and after callbacks),
        # the second time with empty preds/grtrs after super() already cleared them.
        if not self.preds:
            return
''', '''    def _gather_val_outputs(self):
        """Multi-GPU: each process decoded only its share of the validation pages. Exchange the outputs
        through small files so every process computes the metrics on ALL pages, with the same code as on one GPU."""
        tr = self.trainer
        if tr.world_size <= 1:
            return
        import json, os
        from pathlib import Path
        d = Path(f"/tmp/val_gather_{os.environ.get('MASTER_PORT', 'default')}")
        d.mkdir(parents=True, exist_ok=True)
        mine = d / f"rank{tr.global_rank}.json"
        tmp = d / f"rank{tr.global_rank}.json.tmp"
        tmp.write_text(json.dumps({"preds": self.preds, "grtrs": self.grtrs}))
        os.replace(tmp, mine)
        tr.strategy.barrier("val_gather")                 # every process has written its outputs
        preds, grtrs = [], []
        for r in range(tr.world_size):
            o = json.loads((d / f"rank{r}.json").read_text())
            preds += o["preds"]; grtrs += o["grtrs"]
        local = len(self.preds)
        self.preds, self.grtrs = preds, grtrs
        if tr.is_global_zero:
            print(f"  [Val] combined {len(preds)} predictions from {tr.world_size} processes (this one decoded {local})")
        if os.environ.get("VAL_SELFCHECK") == "1" and tr.is_global_zero and preds:
            # test only: decode every validation page in this one process and compare
            from torch.utils.data import DataLoader
            from jazzmus.dataset.smt_dataset import batch_preparation_img2seq
            from jazzmus.dataset.eval_functions import compute_poliphony_metrics
            dl = tr.val_dataloaders[0] if isinstance(tr.val_dataloaders, (list, tuple)) else tr.val_dataloaders
            stage = int(self._stage_calculator(self.current_epoch)); old = self.model.maxlen
            self.preds, self.grtrs = [], []
            self.model.maxlen = min(old, max(512, stage * 550))
            try:
                with torch.no_grad(), tr.precision_plugin.forward_context():
                    for b in DataLoader(dl.dataset, batch_size=1, shuffle=False, num_workers=0,
                                        collate_fn=batch_preparation_img2seq):
                        x, di, y, paths = b
                        self.predict_output((x.to(self.device), di.to(self.device), y.to(self.device), paths))
            finally:
                self.model.maxlen = old
            one = compute_poliphony_metrics(self.preds, self.grtrs); allp = compute_poliphony_metrics(preds, grtrs)
            same = sorted(zip(self.preds, self.grtrs)) == sorted(zip(preds, grtrs))
            print(f"  [Val-selfcheck] one process, {len(self.preds)} pages: CER/SER/LER = "
                  f"{one[0]:.4f}/{one[1]:.4f}/{one[2]:.4f} | combined from {tr.world_size} processes, {len(preds)} pages: "
                  f"{allp[0]:.4f}/{allp[1]:.4f}/{allp[2]:.4f} | identical outputs: {same}")
            self.preds, self.grtrs = preds, grtrs

    def on_validation_epoch_end(self):
        self._gather_val_outputs()
        # Guard: Lightning 2.x can call this hook twice (before and after callbacks),
        # the second time with empty preds/grtrs after super() already cleared them.
        if not self.preds:
            return
''')
print("validation split across GPU processes: patched")
