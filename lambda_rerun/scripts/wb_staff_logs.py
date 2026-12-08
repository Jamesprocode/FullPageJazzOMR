"""Read-only: for the original staff-level training runs, print the loader's own line about synthetic data."""
import re, sys, wandb
api = wandb.Api(timeout=90)
proj = f"{api.default_entity}/jazzmus"
pat = re.compile(r"Added \d+ synthetic pieces|Number of regions in split: train[^\n]{0,40}")
runs = list(api.runs(proj, order="+created_at"))
print(len(runs), "runs in project jazzmus")
for r in runs:
    if r.created_at[:10] >= "2026-12-01":      # tonight's runs
        continue
    head = f"{r.created_at[:16]}  {r.id}  {r.name[:38]:38s} [{r.state}]"
    try:
        p = r.file("output.log").download(root=f"/tmp/wb_staff/{r.id}", replace=True).name
        txt = open(p, errors="replace").read().replace("\r", "\n")
        hits = []
        for m in pat.finditer(txt):
            s = re.sub(r"\s+", " ", m.group(0))
            if s not in hits: hits.append(s)
        ep = re.findall(r"Epoch (\d+):[^\n]{0,30}?/(\d+) ", txt)
        last = f"last epoch {ep[-1][0]}, {ep[-1][1]} batches/epoch" if ep else ""
        print(head, "|", "; ".join(hits[:3]) or "(no loader line)", "|", last)
    except Exception as e:
        print(head, "| no console log stored")
