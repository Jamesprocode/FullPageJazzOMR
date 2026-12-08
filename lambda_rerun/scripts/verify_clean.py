"""Independent check on the training machine, using only the files the loader will read:
does any training page's ground truth equal a validation/test page's ground truth?"""
import re, sys
from pathlib import Path
base = Path(sys.argv[1])
def read(list_path):
    best = {}
    for l in open(list_path):
        p = l.split()
        if len(p) < 3: continue
        m = re.search(r"/img_(\d+)_n(\d+)\.jpg", p[0]); page, n = int(m.group(1)), int(p[2])
        if page not in best or n > best[page][0]: best[page] = (n, p[1])
    norm = lambda t: "\n".join(x.rstrip() for x in t.strip().splitlines())
    return {pg: norm((base / gt).read_text()) for pg, (n, gt) in best.items()}
held = {}
for s in ("val", "test"):
    held[s] = read(base / "jazzmus_pagecrop" / "splits" / f"{s}_0.txt")
for tag, hw_dir, syn_dir in (("ORIGINAL", "jazzmus_pagecrop", "jazzmus_synthetic"),
                             ("CORRECTED", "jazzmus_pagecrop_clean", "jazzmus_synthetic_clean")):
    hw = read(base / hw_dir / "splits" / "train_0.txt"); sy = read(base / syn_dir / "splits" / "train_0.txt")
    hw_set, sy_set = set(hw.values()), set(sy.values())
    for s in ("val", "test"):
        a = sum(t in sy_set for t in held[s].values()); b = sum(t in hw_set for t in held[s].values())
        print(f"{tag:9s} {s:4s}: {len(held[s])} pages | identical to a synthetic train page: {a} | identical to a handwritten train page: {b}")
    print(f"{tag:9s} train pages: handwritten {len(hw)}, synthetic {len(sy)}")
