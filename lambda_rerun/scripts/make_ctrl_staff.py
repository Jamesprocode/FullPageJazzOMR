"""Arrange staff-level data for the size control: same amount removed as the corrected lists, but from pieces
outside validation/test (the held-out pieces' other versions stay in training)."""
import json, os, re, shutil, sys
from pathlib import Path
src_root, ctrl_root, ids = Path(sys.argv[1]), Path(sys.argv[2]), json.load(open(sys.argv[3]))
hw_drop, syn_drop = set(ids["hw_drop"]), set(ids["syn_drop"])
pg = lambda s: int(re.search(r"img_(\d+)_(\d+)\.", s).group(1))
sys_dir = src_root / "data/jazzmus_systems"
dst = sys_dir / "splits_ctrl"; dst.mkdir(exist_ok=True)
lines = [l for l in open(sys_dir / "splits/train_0.txt") if l.strip()]
keep = [l for l in lines if pg(l) not in hw_drop]
(dst / "train_0.txt").write_text("".join(keep))
for s in ("val", "test"): shutil.copyfile(sys_dir / f"splits/{s}_0.txt", dst / f"{s}_0.txt")
(ctrl_root / "data").mkdir(parents=True, exist_ok=True)
link = ctrl_root / "data/jazzmus_systems"
if not link.exists(): os.symlink(sys_dir.resolve(), link)
allsyn = src_root / "data/jazzmus_systems_syn_all"; syn = ctrl_root / "data/jazzmus_systems_syn"
if syn.exists(): shutil.rmtree(syn)
n = 0
for sub in ("jpg", "gt"):
    (syn / sub).mkdir(parents=True)
    for f in sorted((allsyn / sub).iterdir()):
        if f.name.startswith("._") or pg(f.name) in syn_drop: continue
        os.symlink(f.resolve(), syn / sub / f.name); n += sub == "jpg"
held = set(ids["val_pages"]) | set(ids["test_pages"])
assert not ({pg(l) for l in keep} & held)
print(f"control lists: handwritten staves {len(lines)} -> {len(keep)}; synthetic staves 2208 -> {n}")
assert (len(keep), n) == (1539, 1546)
