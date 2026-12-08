"""Read-only: the line where the paper model's first training job states its stage-1 training set."""
import re, wandb
api = wandb.Api(timeout=60)
proj = f"{api.default_entity}/fullpage-jazz-omr"
for rid in ("rz7fwaaq", "nu78n5j4", "wag874ks"):
    r = api.run(f"{proj}/{rid}")
    p = r.file("output.log").download(root=f"/tmp/wb_old/{rid}", replace=True).name
    txt = open(p, errors="replace").read().replace("\r", "\n")
    hits = []
    for l in txt.split("\n"):
        m = re.search(r"\[Dataset/train\] stage=\d+ +(eligible|current)=.{0,110}", l)
        if m and m.group(0)[:40] not in [h[:40] for h in hits]:
            hits.append(re.sub(r"\s+", " ", m.group(0)))
    print(r.created_at[:16], rid, r.name, "| config file:", [a for a in (r.metadata or {}).get("args", [])][:4])
    for h in hits[:10]:
        print("     ", h)
