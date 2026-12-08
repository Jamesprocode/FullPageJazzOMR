"""Read-only: the original r=1.0 runs (the paper's model). Print the lines where the loader states what it loaded."""
import re, wandb
api = wandb.Api(timeout=60)
proj = f"{api.default_entity}/fullpage-jazz-omr"
pat = re.compile(r"Dataset/train\] stage=1 |synthetic=|synthetic samples|Dataset/train\] stage=9")
n = 0
for r in api.runs(proj, order="+created_at"):
    if "100percent" not in r.name:
        continue
    n += 1
    head = f"{r.created_at[:16]}  {r.id}  {r.name}  [{r.state}]"
    try:
        p = r.file("output.log").download(root=f"/tmp/wb_old/{r.id}", replace=True).name
        seen = []
        for l in open(p, errors="replace").read().replace("\r", "\n").split("\n"):
            if pat.search(l):
                s = re.sub(r"\s+", " ", l.strip())[:175]
                if s[:60] not in [x[:60] for x in seen]:
                    seen.append(s)
        print(head)
        for s in seen[:4]:
            print("     ", s)
        if not seen:
            print("      (no loader lines in this log)")
    except Exception:
        print(head, "| no console log stored")
print(n, "runs named *100percent*")
