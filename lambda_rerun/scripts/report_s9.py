"""Report on the final stage of a run on the single-copy split. CPU only; reads the log, the test table and the
saved test predictions. No model is run.
usage: report_s9.py [run] [baseline_dump]
For every final-stage checkpoint: validation SER (from the trainer's '[Final]' line); for the scored ones the test
scores and the number of test pages on which the model wrote the wrong number of staves. Then the checkpoint that
validation picks (single best check, and best average of 3 neighbouring checks) and whether it has been scored."""
import json, re, sys, statistics as st
from pathlib import Path
RUN = sys.argv[1] if len(sys.argv) > 1 else "fullfix_v3"
W = Path("/home/ubuntu/work")
BASE = sys.argv[2] if len(sys.argv) > 2 else str(W / "eval_dump/v3_base_test.json")
log = (W / f"logs/{RUN}.log").read_bytes().decode("utf-8", "replace").replace("\r", "\n")
i = log.rfind("restarted at stage 9"); seg = log[max(i, 0):]
val = {}
for m in re.finditer(r"\[Final\] epoch=(\d+)  val/ser=([0-9.]+)  best=([0-9.]+)  step=(\d+)  lr=([0-9.e+-]+)", seg):
    val.setdefault(int(m.group(1)), (float(m.group(2)), int(m.group(4)), m.group(5)))
have = {int(re.search(r"final_epoch(\d+)", f.name).group(1)) for f in (W / f"runs/{RUN}").glob("final_epoch*.ckpt")}
test = {}
t = W / f"logs/stage9_curve_{RUN}.tsv"
if t.exists():
    for l in t.read_text().splitlines()[1:]:
        c = l.split("\t")
        try: test[int(c[0])] = [float(x) for x in c[1:6]]
        except (ValueError, IndexError): pass
base = json.load(open(BASE))["baseline"]
def nst(s): return s.count("linebreak") + 1
def staff_stats(e):
    f = W / f"eval_dump/s9_{RUN}_e{e}.json"
    if not f.exists(): return None
    d = json.load(open(f)); d = d[list(d.keys())[0]]
    rows = [(p, nst(d[p]["gt"]), nst(d[p]["pred"]), d[p]["ser"], base[p]["ser"]) for p in d if p in base]
    wrong = [r for r in rows if r[1] != r[2]]; right = [r for r in rows if r[1] == r[2]]
    g = lambda rs: (st.mean(r[3] for r in rs), st.mean(r[4] for r in rs)) if rs else (float("nan"), float("nan"))
    return len(rows), len(wrong), sum(r[2] < r[1] for r in wrong), sum(r[2] > r[1] for r in wrong), g(right), g(wrong), rows
print(f"run {RUN}: {len(val)} final-stage checks, {len(have)} checkpoint files, {len(test)} scored on the test pages")
print("epoch    step      lr        val SER | test CER  SER   chord SER | wrong staff count (too few/too many) | page-mean SER model vs baseline: right-count pages, wrong-count pages")
for e in sorted(val):
    v, stp, lr = val[e]; line = f"{e:5d} {stp:8d}  {lr:>9s}  {v:6.2f} |"
    if e in test:
        c = test[e]; line += f" {c[0]:6.2f} {c[1]:6.2f}  {c[4]:6.2f}    |"
        s = staff_stats(e)
        if s: line += f" {s[1]:2d} of {s[0]} ({s[2]}/{s[3]}) | {s[4][0]:.1f} vs {s[4][1]:.1f}, {s[5][0]:.1f} vs {s[5][1]:.1f}"
    print(line)
rows = [(e, val[e][0]) for e in sorted(val) if e in have]
if rows:
    b = min(rows, key=lambda r: (r[1], r[0]))
    print(f"\nvalidation picks: epoch {b[0]} (val SER {b[1]:.2f})" + (f"; test CER {test[b[0]][0]:.2f} SER {test[b[0]][1]:.2f} chord SER {test[b[0]][4]:.2f}" if b[0] in test else "; NOT scored on the test pages yet"))
    if len(rows) >= 3:
        best = None
        for j in range(1, len(rows) - 1):
            a = sum(r[1] for r in rows[j - 1: j + 2]) / 3
            if best is None or a < best[0]: best = (a, rows[j])
        e3 = best[1][0]
        print(f"best average of 3 neighbouring checks: centre epoch {e3} (average {best[0]:.2f}, its own val SER {best[1][1]:.2f})" + (f"; test CER {test[e3][0]:.2f} SER {test[e3][1]:.2f} chord SER {test[e3][4]:.2f}" if e3 in test else "; NOT scored on the test pages yet"))
if test:
    es = sorted(test); print("\ntest SER over the scored checkpoints: " + " ".join(f"{test[e][1]:.2f}" for e in es))
    print("test chord SER:                       " + " ".join(f"{test[e][4]:.2f}" for e in es))
    print("baseline on the same 32 pages: CER 12.82, SER 12.42, chord SER 45.81")
