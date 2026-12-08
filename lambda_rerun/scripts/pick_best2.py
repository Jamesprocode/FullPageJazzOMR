"""List the final-stage checkpoints of a run with the validation SER measured for each, and name the best.
Reads the '[Final] epoch=E  val/ser=X' line that the corrected training code prints at the check that writes
final_epoch<E>.ckpt (two decimals, exact pairing by epoch). Validation pages only; no test data is involved.
usage: pick_best2.py <run_dir> <log> [window]   window > 1: also name the best average over that many neighbouring checks"""
import re, sys
from pathlib import Path
run = Path(sys.argv[1]); log = Path(sys.argv[2]).read_bytes().decode("utf-8", "replace").replace("\r", "\n")
win = int(sys.argv[3]) if len(sys.argv) > 3 else 1
i = log.rfind("restarted at stage 9"); seg = log[max(i, 0):]
val = {}
for m in re.finditer(r"\[Final\] epoch=(\d+)  val/ser=([0-9.]+)  best=([0-9.]+)  step=(\d+)  lr=([0-9.e+-]+)", seg):
    val.setdefault(int(m.group(1)), (float(m.group(2)), int(m.group(4)), m.group(5)))
rows = []
for f in sorted(run.glob("final_epoch*.ckpt")):
    e = int(re.search(r"final_epoch(\d+)", f.name).group(1))
    if e in val: rows.append((e, val[e][0], val[e][1], val[e][2], str(f)))
if not rows: sys.exit("no final-stage checkpoint with a validation score yet")
for e, v, st, lr, f in rows: print(f"epoch {e:5d}  step {st:8d}  lr {lr}  val SER {v:6.2f}")
b = min(rows, key=lambda r: (r[1], r[0]))
print(f"BEST {b[4]} epoch {b[0]} val_ser {b[1]:.2f} n_checkpoints {len(rows)}")
if win > 1 and len(rows) >= win:
    k = win // 2; best = None
    for j in range(k, len(rows) - (win - 1 - k)):
        avg = sum(r[1] for r in rows[j - k: j - k + win]) / win
        if best is None or avg < best[0]: best = (avg, rows[j])
    print(f"BEST_AVG{win} {best[1][4]} epoch {best[1][0]} mean_val_ser {best[0]:.2f} (own val_ser {best[1][1]:.2f})")
