"""List the final-stage checkpoints with the validation SER measured for each during training, and name the best.
The checkpoint written at the validation after epoch E holds the weights of epoch E; its SER is the value the
progress bar shows during epoch E+1. Validation pages only; no test data is involved."""
import re, sys
from pathlib import Path
run = Path(sys.argv[1]); log = Path(sys.argv[2]).read_bytes().decode("utf-8", "replace").replace("\r", "\n")
i = log.rfind("restarted at stage 9")
if i < 0: i = log.rfind("Best-val/ser checkpoint now active")
seg = log[max(i, 0):]
shown = {}
for m in re.finditer(r"Epoch (\d+):[^\n]*?val/chord_ser=([0-9.]+)[^\n]*?val/ser=([0-9.]+)", seg):
    shown.setdefault(int(m.group(1)), (float(m.group(3)), float(m.group(2))))      # first value shown in that epoch
rows = []
for f in sorted(run.glob("final_epoch*.ckpt")):
    e = int(re.search(r"final_epoch(\d+)", f.name).group(1))
    if e + 1 in shown: rows.append((shown[e + 1][0], shown[e + 1][1], e, str(f)))
if not rows: sys.exit("no final-stage checkpoint with a validation score yet")
for ser, chord, e, f in sorted(rows, key=lambda r: r[2]):
    print(f"epoch {e:5d}  val SER {ser:6.2f}  val chord SER {chord:6.2f}")
best = min(rows)        # lowest validation SER; ties go to the lower chord SER, then the earlier epoch
print(f"BEST {best[3]} epoch {best[2]} val_ser {best[0]:.2f} val_chord_ser {best[1]:.2f} n_checkpoints {len(rows)}")
