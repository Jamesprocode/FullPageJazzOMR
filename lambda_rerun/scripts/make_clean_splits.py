"""Write corrected split lists on the training machine: no version of any val/test piece stays in training.
Images and ground truth are not copied or changed; only new split lists are written next to the originals."""
import json, re, shutil, sys
from pathlib import Path
base = Path(sys.argv[1])                      # .../Jazzmuss_Data
ids = json.load(open(sys.argv[2]))            # clean_ids.json
hw_drop, syn_drop = set(ids["hw_drop"]), set(ids["syn_drop"])
held_pages = set(ids["val_pages"]) | set(ids["test_pages"])
pid = lambda line: int(re.search(r"/img_(\d+)_n\d+\.jpg", line).group(1))

def filt(src, dst, drop):
    lines = [l for l in open(src) if l.strip()]
    keep = [l for l in lines if pid(l) not in drop]
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text("".join(keep))
    return lines, keep

# handwritten page crops
src = base / "jazzmus_pagecrop" / "splits"; dst = base / "jazzmus_pagecrop_clean" / "splits"
lines, keep = filt(src / "train_0.txt", dst / "train_0.txt", hw_drop)
for s in ("val", "test"):
    shutil.copyfile(src / f"{s}_0.txt", dst / f"{s}_0.txt")
tr_pages = {pid(l) for l in keep}
assert not (tr_pages & held_pages), "held-out page in handwritten train list"
assert not (tr_pages & hw_drop)
assert {pid(l) for l in open(dst / "val_0.txt")} == set(ids["val_pages"])
assert {pid(l) for l in open(dst / "test_0.txt")} == set(ids["test_pages"])
print(f"handwritten crops: {len(lines)} -> {len(keep)}  (pages {len({pid(l) for l in lines})} -> {len(tr_pages)})")

# synthetic page crops
src = base / "jazzmus_synthetic" / "splits"; dst = base / "jazzmus_synthetic_clean" / "splits"
slines, skeep = filt(src / "train_0.txt", dst / "train_0.txt", syn_drop)
sy_pages = {pid(l) for l in skeep}
assert not (sy_pages & syn_drop)
print(f"synthetic crops:   {len(slines)} -> {len(skeep)}  (pages {len({pid(l) for l in slines})} -> {len(sy_pages)})")
assert (len(lines), len(slines)) == (1688, 2208), "unexpected original list sizes"
assert (len(keep), len(skeep)) == (1539, 1546), "unexpected corrected list sizes"
# every listed file must exist
missing = [p for l in keep + skeep for p in l.split()[:2] if not (base / p).exists()]
print("missing files:", len(missing), missing[:3])
assert not missing
print("OK: corrected lists written")
