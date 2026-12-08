"""Build the single-copy split (v3) on the training machine from the existing data. Originals are not modified:
v3 lives in its own folders and points at the existing image and ground-truth files; only the lower-N crops of the
6 former test pages that move into training are newly generated, with the repository's own crop code."""
import json, os, re, shutil, sys
from pathlib import Path
import cv2
TAG = sys.argv[1]
W = Path("/home/ubuntu/work"); ROOT = W / "Jazzmuss_Data"; V3 = W / f"Jazzmuss_Data_{TAG}"
sys.path.insert(0, str(W / "FullPageJazzOMR"))
from data_prep.prepare_pagecrop import build_gt_from_fullpage
d = json.load(open(W / f"{TAG}_split.json")); PAD = 20
nsys = {int(k): v for k, v in d["n_systems"].items()}

def make_crops(page, toY, out_jpg, out_gt):
    img = cv2.imread(str(ROOT / f"jazzmus_fullpage/jpg/img_{page}.jpg"), cv2.IMREAD_GRAYSCALE)
    gt = ROOT / f"jazzmus_fullpage/gt/img_{page}.txt"; made = []
    for n in range(1, min(11, len(toY))):                       # the full page (n = number of systems) already exists
        (out_gt / f"img_{page}_n{n}.txt").write_text("".join(build_gt_from_fullpage(gt, n)))
        cv2.imwrite(str(out_jpg / f"img_{page}_n{n}.jpg"), img[: min(toY[n - 1] + PAD, img.shape[0]), :])
        made.append(n)
    return made

# 0. check the crop code against existing files of pages that were already in training
tmp = W / f"{TAG}_check"; shutil.rmtree(tmp, ignore_errors=True); (tmp / "jpg").mkdir(parents=True); (tmp / "gt").mkdir()
same_img = same_gt = tot = 0
for p, toY in d["check_toY"].items():
    for n in make_crops(int(p), toY, tmp / "jpg", tmp / "gt"):
        tot += 1
        a = cv2.imread(str(tmp / f"jpg/img_{p}_n{n}.jpg"), 0); b = cv2.imread(str(ROOT / f"jazzmus_pagecrop/jpg/img_{p}_n{n}.jpg"), 0)
        same_img += (a is not None and b is not None and a.shape == b.shape and (a == b).all())
        same_gt += (tmp / f"gt/img_{p}_n{n}.txt").read_text() == (ROOT / f"jazzmus_pagecrop/gt/img_{p}_n{n}.txt").read_text()
print(f"crop code check on existing training pages: {same_img}/{tot} images identical, {same_gt}/{tot} ground truths identical")
assert same_img == tot and same_gt == tot, "regenerated crops differ from the originals"
shutil.rmtree(tmp)

# 1. page crops
pc = V3 / "jazzmus_pagecrop"; shutil.rmtree(V3, ignore_errors=True)
for sub in ("jpg", "gt"):
    (pc / sub).mkdir(parents=True)
    for f in (ROOT / "jazzmus_pagecrop" / sub).iterdir():
        if not f.name.startswith("._"): os.symlink(f, pc / sub / f.name)
new = 0
for p in sorted(int(k) for k in d["need_crops"]):
    new += len(make_crops(p, d["need_crops"][str(p)], pc / "jpg", pc / "gt"))
print(f"new crops generated for {len(d['need_crops'])} former test pages: {new}")
def line(p, n): return f"jazzmus_pagecrop/jpg/img_{p}_n{n}.jpg jazzmus_pagecrop/gt/img_{p}_n{n}.txt {n}\n"
lists = {"train": [line(p, n) for p in d["train"] for n in range(1, min(11, nsys[p]) + 1)],
         "val":   [line(p, n) for p in d["val"] for n in range(1, min(11, nsys[p]) + 1)],
         "test":  [line(p, min(11, nsys[p])) for p in d["test"]]}
(pc / "splits").mkdir()
for s, L in lists.items():
    missing = [x for l in L for x in l.split()[:2] if not (V3 / x).exists()]
    assert not missing, (s, missing[:4])
    (pc / "splits" / f"{s}_0.txt").write_text("".join(L))
# 2. synthetic crops
sd = V3 / "jazzmus_synthetic"; (sd / "splits").mkdir(parents=True)
for sub in ("jpg", "gt"): os.symlink(ROOT / "jazzmus_synthetic" / sub, sd / sub)
drop = set(d["syn_drop"]); pid = lambda l: int(re.search(r"/img_(\d+)_n\d+\.jpg", l).group(1))
sl = [l for l in open(ROOT / "jazzmus_synthetic/splits/train_0.txt") if l.strip()]
sk = [l for l in sl if pid(l) not in drop]; (sd / "splits/train_0.txt").write_text("".join(sk))
# 3. full pages (evaluation)
fp = V3 / "jazzmus_fullpage"; (fp / "splits").mkdir(parents=True)
for sub in ("jpg", "gt"): os.symlink(ROOT / "jazzmus_fullpage" / sub, fp / sub)
for s in ("train", "val", "test"):
    (fp / "splits" / f"{s}_0.txt").write_text("".join(f"data/jazzmus_fullpage/jpg/img_{p}.jpg data/jazzmus_fullpage/gt/img_{p}.txt\n" for p in d[s]))
# 4. staff level
S = W / "ISMIR-Jazzmus/data/jazzmus_systems"; allst = [l for s in ("train", "val", "test") for l in open(S / f"splits/{s}_0.txt") if l.strip()]
spg = lambda l: int(re.search(r"img_(\d+)_(\d+)\.", l).group(1)); (S / f"splits_{TAG}").mkdir(exist_ok=True)
for s in ("train", "val", "test"):
    keep = set(d[s]); (S / f"splits_{TAG}" / f"{s}_0.txt").write_text("".join(l for l in allst if spg(l) in keep))
C = W / f"ISMIR-Jazzmus_{TAG}"; (C / "data").mkdir(parents=True, exist_ok=True)
if not (C / "data/jazzmus_systems").exists(): os.symlink(S, C / "data/jazzmus_systems")
syn = C / "data/jazzmus_systems_syn"; shutil.rmtree(syn, ignore_errors=True); ns = 0
for sub in ("jpg", "gt"):
    (syn / sub).mkdir(parents=True)
    for f in (W / "ISMIR-Jazzmus/data/jazzmus_systems_syn_all" / sub).iterdir():
        if f.name.startswith("._") or spg(f.name) in drop: continue
        os.symlink(f, syn / sub / f.name); ns += sub == "jpg"
cnt = lambda p: sum(1 for l in open(p) if l.strip())
print("page crops  train/val/test:", [cnt(pc / f"splits/{s}_0.txt") for s in ("train", "val", "test")], "| pages:", [len(d[s]) for s in ("train", "val", "test")])
print("synthetic crops kept:", len(sk), "of", len(sl), "| pages:", len({pid(l) for l in sk}))
print("staves      train/val/test:", [cnt(S / f"splits_{TAG}/{s}_0.txt") for s in ("train", "val", "test")], "| synthetic staves kept:", ns)
# 5. content check on the files the loaders will read
norm = lambda t: "\n".join(x.rstrip() for x in t.strip().splitlines())
full = lambda p: norm((ROOT / f"jazzmus_fullpage/gt/img_{p}.txt").read_text())
held = {s: {full(p) for p in d[s]} for s in ("val", "test")}
trn = {full(p) for p in d["train"]}
best = {}
for l in sk:
    p, n = pid(l), int(l.split()[2])
    if p not in best or n > best[p][0]: best[p] = (n, l.split()[1])
syn_full = {norm((V3 / g).read_text()) for n, g in best.values()}
for s in ("val", "test"):
    print(f"{s}: pages whose ground truth equals a handwritten training page: {len(held[s] & trn)}; equals a synthetic training page: {len(held[s] & syn_full)}")
    assert not (held[s] & trn) and not (held[s] & syn_full)
print("OK: built at", V3)
