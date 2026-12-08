"""Arrange the staff-level data for a corrected staff-model training, without changing loader logic:
 - data/jazzmus_systems/splits_clean/: train list without staves of the 20 dropped handwritten pages
 - data/jazzmus_systems_syn/: only synthetic staves of kept pages (symlinks); full set kept as jazzmus_systems_syn_all"""
import json, os, re, shutil, sys
from pathlib import Path
root = Path(sys.argv[1]); ids = json.load(open(sys.argv[2]))
hw_drop, syn_drop = set(ids["hw_drop"]), set(ids["syn_drop"])
held = set(ids["val_pages"]) | set(ids["test_pages"])
pg = lambda s: int(re.search(r"img_(\d+)_(\d+)\.", s).group(1))
src = root / "data/jazzmus_systems/splits"; dst = root / "data/jazzmus_systems/splits_clean"; dst.mkdir(exist_ok=True)
lines = [l for l in open(src / "train_0.txt") if l.strip()]
keep = [l for l in lines if pg(l) not in hw_drop]
(dst / "train_0.txt").write_text("".join(keep))
for s in ("val", "test"): shutil.copyfile(src / f"{s}_0.txt", dst / f"{s}_0.txt")
tr_pages = {pg(l) for l in keep}
assert not (tr_pages & held) and not (tr_pages & hw_drop)
assert {pg(l) for l in open(dst / "val_0.txt")} == set(ids["val_pages"]) and {pg(l) for l in open(dst / "test_0.txt")} == set(ids["test_pages"])
print(f"handwritten staves: {len(lines)} -> {len(keep)} (pages {len({pg(l) for l in lines})} -> {len(tr_pages)}); val {sum(1 for _ in open(dst/'val_0.txt'))}, test {sum(1 for _ in open(dst/'test_0.txt'))}")
syn = root / "data/jazzmus_systems_syn"; allsyn = root / "data/jazzmus_systems_syn_all"
if not allsyn.exists(): syn.rename(allsyn)
if syn.exists(): shutil.rmtree(syn)
n = 0
for sub in ("jpg", "gt"):
    (syn / sub).mkdir(parents=True)
    for f in sorted((allsyn / sub).iterdir()):
        if f.name.startswith("._") or pg(f.name) in syn_drop: continue
        os.symlink(f.resolve(), syn / sub / f.name); n += sub == "jpg"
tot = sum(1 for f in (allsyn / "jpg").iterdir() if not f.name.startswith("._"))
print(f"synthetic staves: {tot} -> {n} (pages {len({pg(f.name) for f in (allsyn/'jpg').iterdir() if not f.name.startswith('._')})} -> {len({pg(f.name) for f in (syn/'jpg').iterdir()})})")
assert (len(lines), tot) == (1688, 2208) and (len(keep), n) == (1539, 1546)
assert len(list(Path(syn).rglob("*.jpg"))) == 1546, "rglob does not see the kept staves"
print("OK")
