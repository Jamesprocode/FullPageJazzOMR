"""Bring the multi-GPU code copy back to the behaviour of the code that trained the paper's model
(commit c163b4f, 2026-03-29), where the copy from the cluster (db11bec) differs in ways that matter:
 1. validation set: every validation page at every stage (first k staves, or the full page if it has fewer);
    db11bec keeps only pages with exactly k staves, which leaves one page at stage 9.
 2. at the final stage, keep a checkpoint at every validation so the final model can be chosen afterwards
    on the full validation pages (new; nothing is chosen with test data).
Run inside the code copy."""
from pathlib import Path

def sub(path, old, new, count=1):
    p = Path(path); s = p.read_text()
    assert s.count(old) == count, f"{path}: expected {count} of {old[:50]!r}, found {s.count(old)}"
    p.write_text(s.replace(old, new))

sub("datasets/page_crop_dataset.py", '''            # Val: strict — only samples with n == current stage (flat, ~105/stage)
            if self.split == "val":
                self._cached_eligible = [
                    i for i, (_, _, n) in enumerate(self.samples) if n == clamped
                ]
                self._cached_stage = stage
                n_dist = dict(sorted(Counter(self.samples[i][2] for i in self._cached_eligible).items()))
                print(f"  [Dataset/val] stage={stage}  eligible={len(self._cached_eligible)}  n_dist={n_dist}")
                return self._cached_eligible

''', "")

sub("train.py", '''        # ── final-stage early stopping ────────────────────────────────────────
        if self._at_final:
''', '''        # ── final-stage early stopping ────────────────────────────────────────
        if self._at_final:
            # keep every final-stage validation checkpoint; the final model is chosen afterwards on validation pages
            trainer.save_checkpoint(str(Path(self.weights_dir) / f"final_epoch{trainer.current_epoch:05d}.ckpt"))
''')
print("validation set and final-stage checkpoints patched")
