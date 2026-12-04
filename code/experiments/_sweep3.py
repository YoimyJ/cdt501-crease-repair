#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""[EN] Sweep v3: wider margin, lower length gate, bigger closing, width cap 8.
[中] 第三轮：更大内缩、降低长度门槛、加大闭运算、宽度上限 8。"""
import sys, math, os
sys.path.insert(0, "/root/oldphoto")
import cv2, numpy as np
from skimage.filters import frangi
from skimage.morphology import skeletonize

FIG = "/root/oldphoto/indiv/figures/sweep3"
os.makedirs(FIG, exist_ok=True)
IDS = ["c_036", "c_091", "c_050", "c_024", "c_046", "c_095"]
CFG = [("m20_l15_w8_c9_q98", 20, 0.15, 8, 9, 98.0),
       ("m20_l15_w8_c11_q98", 20, 0.15, 8, 11, 98.0),
       ("m24_l12_w10_c11_q98", 24, 0.12, 10, 11, 98.0),
       ("m24_l15_w10_c11_q99", 24, 0.15, 10, 11, 99.0)]


def run(gray, pad, margin, min_len, max_w, close_k, q, sigmas=(3.0, 6.0, 10.0), pre=1.2):
    h, w = gray.shape
    v = np.zeros((h, w), np.uint8)
    l, t, r, b = pad
    v[t:h - b, l:w - r] = 255
    v = cv2.erode(v, np.ones((2 * margin + 1, 2 * margin + 1), np.uint8))

    g = cv2.GaussianBlur(gray, (0, 0), pre)
    resp = frangi(g.astype(np.float32) / 255.0, sigmas=sigmas, black_ridges=False)
    lo, hi = float(resp.min()), float(resp.max())
    resp = (resp - lo) / (hi - lo + 1e-8)
    vi = resp[v > 0]
    thr = float(np.percentile(vi, q))
    m = ((resp > thr) & (v > 0)).astype(np.uint8) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((close_k, close_k), np.uint8))

    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, 8, cv2.CV_32S)
    diag = math.hypot(h, w)
    keep = np.zeros_like(m)
    for i in range(1, n):
        area = int(stats[i, 4])
        if area < 80:
            continue
        sk = skeletonize(lab == i)
        L = float(sk.sum())
        if L < 1:
            continue
        if L >= min_len * diag and area / L <= max_w:
            keep[lab == i] = 255
    return cv2.dilate(keep, np.ones((3, 3), np.uint8))


for name, mg, ml, mw, ck, q in CFG:
    tot = 0
    for pid in IDS:
        geom = json.load(open("/root/oldphoto/out/show2/%s/geom.json" % pid)) if False else __import__("json").load(open("/root/oldphoto/out/show2/%s/geom.json" % pid))
        img = cv2.imread("/root/oldphoto/indiv/data/img/%s.png" % pid)
        keep = run(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), geom["pad"], mg, ml, mw, ck, q)
        pct = float((keep > 0).mean() * 100)
        tot += pct
        ov = img.copy()
        ov[keep > 0] = (0.45 * ov[keep > 0] + 0.55 * np.array([0, 0, 255])).astype(np.uint8)
        cv2.imwrite(os.path.join(FIG, "%s_%s.jpg" % (name, pid)), ov, [cv2.IMWRITE_JPEG_QUALITY, 85])
        print("%-22s %-7s %.3f%%" % (name, pid, pct))
    print("   -> mean %.3f%%\n" % (tot / len(IDS)))
