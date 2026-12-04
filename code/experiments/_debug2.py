#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""[EN] Per-component diagnosis on valid region.
[中] 有效区内逐连通域诊断。"""
import sys, math, json
sys.path.insert(0, "/root/oldphoto")
import cv2, numpy as np
from skimage.filters import frangi
from skimage.morphology import skeletonize

IDS = ["c_036", "c_091", "c_050"]
for pid in IDS:
    geom = json.load(open("/root/oldphoto/out/show2/%s/geom.json" % pid))
    l, t, r, b = geom["pad"]
    img = cv2.imread("/root/oldphoto/indiv/data/img/%s.png" % pid)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    v = np.zeros((h, w), np.uint8)
    v[t:h - b, l:w - r] = 255
    v = cv2.erode(v, np.ones((17, 17), np.uint8))

    g = cv2.GaussianBlur(gray, (0, 0), 1.2)
    resp = frangi(g.astype(np.float32) / 255.0, sigmas=(3.0, 6.0, 10.0), black_ridges=False)
    lo, hi = float(resp.min()), float(resp.max())
    resp = (resp - lo) / (hi - lo + 1e-8)
    vi = resp[v > 0]
    diag = math.hypot(h, w)
    print("\n== %s  diag=%.0f  resp_valid max=%.3f p99=%.3f p999=%.3f" % (
        pid, diag, vi.max(), np.percentile(vi, 99), np.percentile(vi, 99.9)))
    for q in (98, 99, 99.5):
        thr = float(np.percentile(vi, q))
        m = ((resp > thr) & (v > 0)).astype(np.uint8) * 255
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        n, lab, stats, _ = cv2.connectedComponentsWithStats(m, 8, cv2.CV_32S)
        cand = sorted(range(1, n), key=lambda i: -stats[i, 4])[:5]
        print("  q=%s thr=%.3f comps=%d" % (q, thr, n - 1))
        for i in cand:
            area = int(stats[i, 4])
            if area < 20:
                continue
            sk = skeletonize(lab == i)
            L = float(sk.sum()); W = area / L if L else 0
            bb = stats[i][:4]
            print("     area=%5d len=%6.1f (%.2f diag) width=%5.1f bbox=%dx%d" % (
                area, L, L / diag, W, bb[2], bb[3]))
