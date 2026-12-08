"""Pooled (corpus-level) and per-page scores of saved predictions against the common ground truth."""
import json, os, sys
for k, v in (("EV_DATA", "/home/ubuntu/work/Jazzmuss_Data"), ("EV_YOLO", "x"), ("EV_BASE_SMT", "x"), ("EV_CKPTS", "{}")):
    os.environ.setdefault(k, v)
os.environ["CUDA_VISIBLE_DEVICES"] = ""
A = [os.path.abspath(a) for a in sys.argv[1:]]
sys.path.insert(0, "/home/ubuntu/work"); sys.path.insert(0, "/home/ubuntu/work/FullPageJazzOMR"); os.chdir("/home/ubuntu/work/FullPageJazzOMR")
import eval_env as E
from rescore_lib import canon
for f in A:
    d = json.load(open(f))
    for system, pages in d.items():
        P = [canon(r["pred"]) for r in pages.values()]; G = [canon(r["gt"]) for r in pages.values()]
        c, s, l = E.compute_poliphony_metrics(P, G)
        pm = [E.per_page_record(p, g) for p, g in zip(P, G)]
        m = {k: sum(x[k] for x in pm) / len(pm) for k in ("cer", "ser", "ler", "root_ser", "chord_ser")}
        print("%s:%s: %d pages | pooled over all pages: CER %.2f SER %.2f LER %.2f | per-page mean: CER %.2f SER %.2f LER %.2f root %.2f chord %.2f"
              % (os.path.basename(f), system, len(P), c, s, l, m["cer"], m["ser"], m["ler"], m["root_ser"], m["chord_ser"]))
