"""CPU-only: page augmentation keeps size and value range; cost per image. Single thread."""
import os, sys, time
os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.path.insert(0, "/home/ubuntu/work/FullPageJazzOMR_fix")
import numpy as np, torch, cv2, glob
torch.set_num_threads(1); cv2.setNumThreads(1)
from jazzmus.dataset.data_preprocessing import augment_page, convert_img_to_tensor
np.random.seed(0); torch.manual_seed(0)
files = sorted(glob.glob("/home/ubuntu/work/Jazzmuss_Data_aug/jazzmus_pagecrop/jpg/img_0_n*.jpg"))
ok = True
for f in [files[0], files[len(files)//2], files[-1]]:
    n = int(f.split("_n")[-1].split(".")[0]); img = cv2.imread(f, cv2.IMREAD_GRAYSCALE); h, w = img.shape
    th = n * 256; tw = max(1, round(w * th / h)); img = cv2.resize(img, (tw, th), interpolation=cv2.INTER_LINEAR)
    ref = convert_img_to_tensor(img); ts = []; diffs = []
    for _ in range(8):
        t = time.time(); x = augment_page(img, n); ts.append(time.time() - t)
        good = (tuple(x.shape) == tuple(ref.shape)) and x.dtype == ref.dtype and float(x.min()) >= 0 and float(x.max()) <= 1
        ok &= good; diffs.append(float((x - ref).abs().mean()))
    print(f"n={n:2d}  image {th}x{tw}  output {tuple(x.shape)} {x.dtype}  same shape/range as un-augmented: {good}  mean change {np.mean(diffs):.3f}  time {np.mean(ts)*1000:.0f} ms (max {max(ts)*1000:.0f})")
print("OK" if ok else "FAILED"); sys.exit(0 if ok else 1)
