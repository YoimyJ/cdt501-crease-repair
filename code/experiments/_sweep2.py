#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""[EN] Sweep v2: valid-region masking + width cap.
[中] 第二轮调参：有效区屏蔽 + 宽度上限。"""
import sys, math, os, json
sys.path.insert(0, "/root/oldphoto")
import cv2, numpy as np
from skimage.filters import frangi
from skimage.morphology import skeletonize

FIG = "/root/oldphoto/indiv/figures/sweep2"
os.makedirs(FIG, exist_ok=True)
IDS = ["c_091", "c_036", "c_050", "c_024", "c_046", "c_095"]
CFG = [("q99_w12", 99.0, 12), ("q99_w18", 99.0, 18), ("q99_w26", 99.0, 26),
       ("q995_w18", 99.5, 18)]


def valid_mask(shape, pad, margin=8):
    h, w = shape
    l, t, r, b = pad
    m = np.zeros((h, w), np.uint8)
    m[t:h - b, l:w - r] = 255
    return cv2.erode(m, np.ones((2 * margin + 1, 2 * margin + 1), np.uint8))


def run(gray, pad, q, max_w, sigmas=(3.0, 6.0, 10.0), pre=1.2, min_len=0.3):
    g = cv2.GaussianBlur(gray, (0, 0), pre)
    r = frangi(g.astype(np.float32) / 255.0, sigmas=sigmas, black_ridges=False)
    lo, hi = float(r.min()), float(r.max())
    r = (r - lo) / (hi - lo + 1e-8)
    v = valid_mask(gray.shape, pad)
    thr = float(np.percentile(r[v > 0], q)) if (v > 0).any() else 1.0
    m = ((r > thr) & (v > 0)).astype(np.uint8) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, 8, cv2.CV_32S)
    diag = math.hypot(*gray.shape)
    keep = np.zeros_like(m)
    for i in range(1, n):
        area = int(stats[i, 4])
        if area < 60:
            continue
        sk = skeletonize(lab == i)
        length = float(sk.sum())
        if length < 1:
            continue
        width = area / length
        if length >= min_len * diag and width <= max_w:
            keep[lab == i] = 255
    keep = cv2.dilate(keep, np.ones((3, 3), np.uint8))
    return keep


print("cfg\timage\tband%\tsec")
for name, q, mw in CFG:
    for pid in IDS:
        geom = json.load(open("/root/oldphoto/out/show2/%s/geom.json" % pid))
        img = cv2.imread("/root/oldphoto/indiv/data/img/%s.png" % pid)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        keep = run(gray, geom["pad"], q, mw)
        pct = float((keep > 0).mean() * 100)
        ov = img.copy()
        ov[keep > 0] = (0.45 * ov[keep > 0] + 0.55 * np.array([0, 0, 255])).astype(np.uint8)
        cv2.imwrite(os.path.join(FIG, "%s_%s.jpg" % (name, pid)), ov, [cv2.IMWRITE_JPEG_QUALITY, 85])
        print("%s\t%s\t%.3f" % (name, pid, pct))
