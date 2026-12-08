"""A handwritten TEST page next to a handwritten TRAINING page of the same tune (from the split lists on the cluster)."""
import cv2, numpy as np, re
from pathlib import Path
D = Path("/home/ubuntu/work/Jazzmuss_Data/jazzmus_fullpage")
rd = lambda s: {int(re.search(r"img_(\d+)\.jpg", l).group(1)) for l in open(D / f"splits/{s}_0.txt") if l.strip()}
te, tr = 29, 46
assert te in rd("test") and tr in rd("train")
norm = lambda i: "\n".join(x.rstrip() for x in (D / f"gt/img_{i}.txt").read_text().strip().splitlines())
print("test list has img_29:", te in rd("test"), "| training list has img_46:", tr in rd("train"), "| transcriptions identical:", norm(te) == norm(tr))
H = 1500
def load(i):
    im = cv2.imread(str(D / f"jpg/img_{i}.jpg")); return cv2.resize(im, (int(im.shape[1] * H / im.shape[0]), H), interpolation=cv2.INTER_AREA)
def cap(im, t1, t2):
    bar = np.full((110, im.shape[1], 3), 255, np.uint8)
    cv2.putText(bar, t1, (15, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 0, 200), 3, cv2.LINE_AA)
    cv2.putText(bar, t2, (15, 92), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (60, 60, 60), 2, cv2.LINE_AA)
    return np.vstack([bar, im])
a, b = load(te), load(tr)
out = np.hstack([cap(a, "TEST page (handwritten)", "jazzmus_fullpage/jpg/img_29.jpg"), np.full((H + 110, 30, 3), 255, np.uint8),
                 cap(b, "TRAINING page (handwritten)", "jazzmus_fullpage/jpg/img_46.jpg")])
cv2.imwrite("/home/ubuntu/work/leak_example_hw_29_46.jpg", out, [cv2.IMWRITE_JPEG_QUALITY, 85])
