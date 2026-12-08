"""Per-page scores of the most recent validation pass of the running job (reads the gathered predictions; no model is run)."""
import json, glob, os, sys, time
from jazzmus.dataset.eval_functions import compute_poliphony_metrics
ds = sorted(glob.glob("/tmp/val_gather_*"), key=os.path.getmtime)
d = ds[-1]; fs = sorted(glob.glob(d + "/rank*.json"))
print("gather dir", d, "| files", len(fs), "| written", time.strftime("%H:%M:%S", time.gmtime(max(os.path.getmtime(f) for f in fs))), "UTC")
P, G = [], []
for f in fs:
    o = json.load(open(f)); P += o["preds"]; G += o["grtrs"]
c, s, l = compute_poliphony_metrics(P, G); print(f"pooled over {len(P)} pages: CER {c:.2f} SER {s:.2f} LER {l:.2f}")
rows = []
for p, g in zip(P, G):
    _, ser, _ = compute_poliphony_metrics([p], [g])
    rows.append((ser, len(g.split()), len(p.split()), g.count("<linebreak>") + g.count("linebreak") , p.count("<linebreak>") + p.count("linebreak"), g[:60].replace("\n", " | ")))
for r in sorted(rows, reverse=True):
    print(f"SER {r[0]:6.1f}  truth tokens {r[1]:5d}  predicted tokens {r[2]:5d}  truth/pred line breaks {r[3]}/{r[4]}")
