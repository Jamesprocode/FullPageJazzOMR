"""Rebuild the training set from the cluster's data folders with the project's own dataset code and print the
per-stage composition, to compare with what the original March training jobs printed (kept in their W&B logs)."""
import io, os, re, sys, contextlib
os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.path.insert(0, "/home/ubuntu/work/FullPageJazzOMR"); os.chdir("/home/ubuntu/work/FullPageJazzOMR")
import gin
from datasets.page_crop_dataset import PageCropDataset
gin.parse_config("PageCropDataset.system_height=256\nPageCropDataset.num_cl_stages=9\nPageCropDataset.final_stage=9\n"
                 "PageCropDataset.curriculum_start=1\nPageCropDataset.replay_ratio=1.0\nPageCropDataset.fixed_img_height=None")
D = "/home/ubuntu/work/Jazzmuss_Data"
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    ds = PageCropDataset(data_path=f"{D}/jazzmus_pagecrop", split="train", fold=0, augment=False,
                         synthetic_data_path=f"{D}/jazzmus_synthetic")
    for s in range(1, 10):
        ds.set_stage_direct(s); len(ds)
for l in buf.getvalue().split("\n"):
    if "PageCropDataset [train" in l or "[Dataset/train]" in l:
        print(re.sub(r"\s+", " ", l.strip())[:330])
