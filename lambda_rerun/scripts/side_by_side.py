"""One concrete example: a handwritten TEST page next to a synthetic TRAINING page of the same piece."""
import cv2, numpy as np, re
from pathlib import Path
D = Path("/home/ubuntu/work/Jazzmuss_Data")
hw_test, syn = 10, 10                          # handwritten page 10 (test) ; synthetic page 10 (training list)
test_line = [l for l in open(D / "jazzmus_pagecrop/splits/test_0.txt") if f"/img_{hw_test}_n" in l][0].strip()
syn_lines = [l.strip() for l in open(D / "jazzmus_synthetic/splits/train_0.txt") if re.search(rf"/img_{syn}_n\d+\.jpg", l)]
n = int(test_line.split()[2]); last = [l for l in syn_lines if l.endswith(f" {n}")][0]
norm = lambda p: "\n".join(x.rstrip() for x in (D / p).read_text().strip().splitlines())
g_hw, g_syn = norm(test_line.split()[1]), norm(last.split()[1])
print("test list line:      ", test_line)
print("training list line:  ", last, f"(and {len(syn_lines) - 1} more crops of the same synthetic page)")
print("transcriptions identical:", g_hw == g_syn, "| lines:", len(g_hw.split(chr(10))))
print("first lines:", g_hw.split(chr(10))[:7])
a = cv2.imread(str(D / test_line.split()[0])); b = cv2.imread(str(D / last.split()[0]))
H = 1500
rs = lambda im: cv2.resize(im, (int(im.shape[1] * H / im.shape[0]), H), interpolation=cv2.INTER_AREA)
a, b = rs(a), rs(b)
def cap(im, t1, t2):
    bar = np.full((110, im.shape[1], 3), 255, np.uint8)
    cv2.putText(bar, t1, (15, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 0, 200), 3, cv2.LINE_AA)
    cv2.putText(bar, t2, (15, 92), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (60, 60, 60), 2, cv2.LINE_AA)
    return np.vstack([bar, im])
out = np.hstack([cap(a, "TEST page (handwritten)", test_line.split()[0]), np.full((H + 110, 30, 3), 255, np.uint8),
                 cap(b, "TRAINING page (synthetic)", last.split()[0])])
cv2.imwrite("/home/ubuntu/work/leak_example_img10.jpg", out, [cv2.IMWRITE_JPEG_QUALITY, 85]); print("image", out.shape)
