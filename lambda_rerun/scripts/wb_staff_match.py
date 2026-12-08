"""Read-only: find the W&B runs that produced the two staff checkpoints (by best val/ser), with batches per epoch."""
import re, wandb
api = wandb.Api(timeout=90)
proj = f"{api.default_entity}/jazzmus"
want = {"smt_pre_syn_medium.ckpt (paper baseline)": 11.8458, "smt_0.ckpt (full-page start)": 7.8972}
rows = []
for r in api.runs(proj, order="+created_at"):
    if r.created_at[:10] >= "2026-12-01" or "syn" not in r.name or r.state not in ("finished", "failed", "crashed"):
        continue
    try:
        h = r.history(keys=["val/ser", "epoch", "trainer/global_step"], samples=3000, pandas=False)
    except Exception as e:
        h = []
    if not h:
        s = r.summary
        rows.append((r.created_at[:16], r.id, r.name, None, s.get("epoch"), s.get("trainer/global_step"), None)); continue
    best = min(x["val/ser"] for x in h if x.get("val/ser") is not None)
    ep = max(x["epoch"] for x in h if x.get("epoch") is not None)
    st = max(x["trainer/global_step"] for x in h if x.get("trainer/global_step") is not None)
    # batches per epoch from two validation points one epoch apart
    pts = sorted({(x["epoch"], x["trainer/global_step"]) for x in h if x.get("epoch") is not None})
    bpe = None
    if len(pts) >= 2:
        (e0, s0), (e1, s1) = pts[0], pts[-1]
        if e1 > e0: bpe = (s1 - s0) / (e1 - e0)
    rows.append((r.created_at[:16], r.id, r.name, best, ep, st, bpe))
for d, i, n, best, ep, st, bpe in rows:
    tag = ""
    for k, v in want.items():
        if best is not None and abs(best - v) < 0.0006: tag = "  <== " + k
    fold = re.search(r"fold(\d)", n)
    print(f"{d} {i} {n[:44]:44s} best val/ser={best if best is None else round(best, 4)}  last epoch={ep}  steps={st}  batches/epoch={bpe if bpe is None else round(bpe, 1)}{tag}")
