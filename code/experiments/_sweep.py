#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""[EN] Parameter sweep for ridge detection: scale set, pre-blur, quantile, slimness rule.
[中] 脊线检测调参：尺度、预平滑、分位、细长度判据。"""
import sys, math, os, json
sys.path.insert(0, "/root/oldphoto")
import cv2, numpy as np
from skimage.filters import frangi
from skimage.morphology import skeletonize

FIG = "/root/oldphoto/indiv/figures/sweep"
os.makedirs(FIG, exist_ok=True)

CFG = [
    ("s1_q99",   (2.0, 4.0, 7.0),  0.0, 99.0, 0.25, 18),
    ("s1_q995",  (2.0, 4.0, 7.0),  0.0, 99.5, 0.25, 18),
    ("s2_q99",   (3.0, 6.0, 10.0), 0.0, 99.0, 0.25, 18),
    ("s2b_q99",  (3.0, 6.0, 10.0), 1.2, 99.0, 0.25, 18),
    ("s2b_q995", (3.0, 6.0, 10.0), 1.2, 99.5, 0.25, 22),
    ("s3b_q99",  (4.0, 8.0, 14.0), 1.2, 99.0, 0.25, 22),
]
IDS = ["c_091", "c_036", "c_050", "c_024"]


def run(gray, sigmas, pre, q, min_len, max_w):
    g = cv2.GaussianBlur(gray, (0, 0), pre) if pre > 0 else gray
    r = frangi(g.astype(np.float32) / 255.0, sigmas=sigmas, black_ridges=False)
    lo, hi = float(r.min()), float(r.max())
    r = (r - lo) / (hi - lo + 1e-8)
    thr = float(np.percentile(r, q))
    m = (r > thr).astype(np.uint8) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, 8, cv2.CV_32S)
    diag = math.hypot(*gray.shape)
    keep = np.zeros_like(m)
    info = []
    for i in range(1, n):
        area = int(stats[i, 4])
        if area < 40:
            continue
        sk = skeletonize(lab == i)
        length = float(sk.sum())
        if length < 1:
            continue
        width = area / length
        if length >= min_len * diag and width <= max_w:
            keep[lab == i] = 255
            info.append((area, round(length, 1), round(width, 1)))
    keep = cv2.dilate(keep, np.ones((3, 3), np.uint8))
    return keep, r, info


rows = []
for name, sig, pre, q, ml, mw in CFG:
    for pid in IDS:
        g = cv2.cvtColor(cv2.imread("/root/oldphoto/indiv/data/img/%s.png" % pid), cv2.COLOR_BGR2GRAY)
        keep, r, info = run(g, sig, pre, q, ml, mw)
        pct = float((keep > 0).mean() * 100)
        rows.append((name, pid, round(pct, 3), len(info)))
        img = cv2.imread("/root/oldphoto/indiv/data/img/%s.png" % pid)
        ov = img.copy()
        ov[keep > 0] = (0.45 * ov[keep > 0] + 0.55 * np.array([0, 0, 255])).astype(np.uint8)
        cv2.imwrite(os.path.join(FIG, "%s_%s.jpg" % (name, pid)), ov, [cv2.IMWRITE_JPEG_QUALITY, 85])
    print("CFG %-9s done" % name)

print("\ncfg\timage\tband%\tcomps")
for r_ in rows:
    print("%s\t%s\t%.3f\t%d" % r_)
json.dump(rows, open("/root/oldphoto/indiv/metrics/sweep.json", "w"), indent=2)
