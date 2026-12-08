import json, glob, sys
from jazzmus.dataset.eval_functions import compute_poliphony_metrics
P, G = [], []
for f in sorted(glob.glob(sys.argv[1] + "/rank*.json")):
    o = json.load(open(f)); P += o["preds"]; G += o["grtrs"]
per = [compute_poliphony_metrics([p], [g])[1] for p, g in zip(P, G)]
i = max(range(len(P)), key=lambda k: per[k])
print("outlier sample: SER %.1f ; ground truth starts:" % per[i]); print("\n".join(G[i].splitlines()[:9]))
print("  ... prediction has %d lines, ground truth %d lines" % (len(P[i].splitlines()), len(G[i].splitlines())))
print("pooled CER/SER/LER, all %d pages:      %.2f / %.2f / %.2f" % ((len(P),) + tuple(compute_poliphony_metrics(P, G))))
P2 = [p for k, p in enumerate(P) if k != i]; G2 = [g for k, g in enumerate(G) if k != i]
print("pooled CER/SER/LER, without that page: %.2f / %.2f / %.2f" % tuple(compute_poliphony_metrics(P2, G2)))
