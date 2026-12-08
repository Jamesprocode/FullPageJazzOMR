"""Score every system against ONE common ground truth, using the repository's own metric code.
The paper's script scores the baseline against the raw file (which has 'X' markers and a few lines the tokenizer
drops) and the full-page model against the tokenizer-normalised text. Here both texts are brought to one canonical
form, checked to be identical, and every prediction is scored against it.
usage: rescore.py out.csv dump1.json [dump2.json ...]   (system names are prefixed with the dump's file stem)"""
import json, os, sys
from pathlib import Path
for k, v in (("EV_DATA", "/home/ubuntu/work/Jazzmuss_Data"), ("EV_YOLO", "x"), ("EV_BASE_SMT", "x"), ("EV_CKPTS", "{}")):
    os.environ.setdefault(k, v)
os.environ["CUDA_VISIBLE_DEVICES"] = ""
ARGS = [str(Path(a).resolve()) for a in sys.argv[1:]]          # resolve before changing directory
sys.path.insert(0, "/home/ubuntu/work/FullPageJazzOMR"); os.chdir("/home/ubuntu/work/FullPageJazzOMR")
import eval_env as E
import pandas as pd

DROPPED = ("!!pagebreak", "*I", "*F:", "!LO")       # lines the tokenizer removes from the ground truth
def canon(t):
    out = []
    for l in t.split("\n"):
        l = l.replace("X", "")                       # 'X' note markers exist only in the raw ground-truth files
        if any(s in l for s in DROPPED): continue
        out.append(l)
    while out and out[-1].strip() == "": out.pop()   # trailing newline differs between pipelines
    if out and out[-1].startswith("*-"): out[-1] = "*-\t*-"   # tokenizer writes the last line as '*-<tab>*b:none'
    return "\n".join(out)

rows, gts = [], {}
for f in ARGS[1:]:
    d = json.load(open(f)); stem = Path(f).stem
    for system, pages in d.items():
        for page, r in pages.items():
            g = canon(r["gt"])
            if page in gts and gts[page] != g:
                a, b = gts[page].split("\n"), g.split("\n")
                diff = [(x, y) for x, y in zip(a, b) if x != y][:3]
                raise SystemExit(f"ground truth differs after canonicalisation: {page} in {stem}/{system}: {len(a)} vs {len(b)} lines, first diffs {diff}")
            gts.setdefault(page, g)
            same = E.per_page_record(canon(r["pred"]), g)
            rows.append({"page_name": page, "system": f"{stem}:{system}", **{f"same_{k}": v for k, v in same.items()},
                         **{f"script_{k}": r[k] for k in E.METRIC_KEYS}})
df = pd.DataFrame(rows); df.to_csv(ARGS[0], index=False)
print(f"{len(gts)} pages; canonical ground truth identical across all systems and dumps")
cols = ["cer", "ser", "ler", "kern_cer", "kern_ser", "kern_ler", "root_ser", "chord_ser"]
for conv, label in (("script", "as scored by the paper's script"), ("same", "same ground truth for every system")):
    print(f"\n{label}\n{'system':52s}" + "".join(f"{c:>10s}" for c in cols))
    for s, g in df.groupby("system", sort=False):
        print(f"{s:52s}" + "".join(f"{g[f'{conv}_{c}'].mean():10.2f}" for c in cols))
