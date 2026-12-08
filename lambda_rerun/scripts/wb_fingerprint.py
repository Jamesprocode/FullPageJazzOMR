import re, wandb
api = wandb.Api(timeout=60); proj = f"{api.default_entity}/fullpage-jazz-omr"
for rid in ("rz7fwaaq", "wag874ks"):
    r = api.run(f"{proj}/{rid}")
    txt = open(r.file("output.log").download(root=f"/tmp/wb_old/{rid}", replace=True).name, errors="replace").read().replace("\r", "\n")
    seen = {}
    for l in txt.split("\n"):
        m = re.search(r"\[Dataset/train\] stage=(\d+) .*?n_dist=\{[^}]*\}", l)
        if m and m.group(1) not in seen: seen[m.group(1)] = re.sub(r"\s+", " ", m.group(0))
    print(f"--- original job {rid}, started {r.created_at[:16]} UTC, name {r.name}")
    for k in sorted(seen, key=int): print(seen[k][:330])
