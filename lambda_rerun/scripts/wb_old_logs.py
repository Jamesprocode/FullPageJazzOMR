"""Read-only: find the original r=1 training runs on W&B and print what they logged when loading data."""
import os, re, sys, wandb
api = wandb.Api(timeout=60)
ent = api.default_entity; proj = f"{ent}/fullpage-jazz-omr"
runs = [r for r in api.runs(proj, order="+created_at") if not r.name.startswith(("clean_", "fullclean", "ddp_test", "val_test"))]
print(f"project {proj}: {len(runs)} runs from before tonight")
pat = re.compile(r"synthetic samples from|PageCropDataset \[train|Train samples|Batch size|LR  |Resuming from|\[Dataset/train\] stage=9")
for r in runs:
    if "replay" not in r.name and "pagecrop" not in r.name: continue
    line = f"{r.created_at[:16]}  {r.id}  {r.name:40s} {r.state:9s}"
    try:
        p = r.file("output.log").download(root=f"/tmp/wb_old/{r.id}", replace=True).name
        txt = open(p, errors="replace").read().replace("\r", "\n")
        hits = []
        for l in txt.split("\n"):
            if pat.search(l) and l.strip()[:150] not in hits: hits.append(l.strip()[:150])
        print(line); [print("      ", h) for h in hits[:7]]
    except Exception as e:
        print(line, "| no console log:", str(e)[:60])
