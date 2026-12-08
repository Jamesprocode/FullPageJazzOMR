"""Baseline on the same content the curriculum validates at stage k: the first k staves of each of the 15 August
validation pages (whole page when it has fewer). From saved baseline predictions; CPU only, no model is run."""
import json, re, statistics as st
from jazzmus.dataset.eval_functions import compute_poliphony_metrics
DROPPED = ("!!pagebreak", "*I", "*F:", "!LO")
def canon(t):
    out = []
    for l in t.split("\n"):
        l = l.replace("X", "")
        if any(s in l for s in DROPPED): continue
        out.append(l)
    while out and out[-1].strip() == "": out.pop()
    if out and out[-1].startswith("*-"): out[-1] = "*-\t*-"
    return "\n".join(out)
def staves(t):
    out, cur = [], []
    for l in t.split("\n"):
        if "!!linebreak" in l: out.append(cur); cur = []
        else: cur.append(l)
    out.append(cur); return out
def firstk(t, k):
    s = staves(t)[:k]
    return "\n!!linebreak:original\n".join("\n".join(x) for x in s)
d = json.load(open("/home/ubuntu/work/eval_dump/aug_base_val.json"))["baseline"]
pages = [p for p in d if p != "img_71"]
C = {p: (canon(d[p]["pred"]), canon(d[p]["gt"])) for p in pages}
bad = [p for p in pages if len(staves(C[p][0])) != len(staves(C[p][1]))]
print("validation pages:", len(pages), "| pages where predicted and true staff counts differ:", bad)
print("staves per page:", sorted(len(staves(C[p][1])) for p in pages))
for k in range(1, 10):
    P = [firstk(C[p][0], k) for p in pages]; G = [firstk(C[p][1], k) for p in pages]
    c, s, l = compute_poliphony_metrics(P, G)
    print(f"first {k} staves: baseline pooled CER {c:5.2f}  SER {s:5.2f}  LER {l:5.2f}")
P = [C[p][0] for p in pages]; G = [C[p][1] for p in pages]
print("whole pages:     baseline pooled CER %5.2f  SER %5.2f  LER %5.2f" % tuple(compute_poliphony_metrics(P, G)))
