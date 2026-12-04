#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""[EN] Diagnose why the band acceptance drops components.
[中] 诊断连通域为何被筛掉。"""
import sys, math
sys.path.insert(0, "/root/oldphoto")
import cv2, numpy as np
from indiv.crease_ridge import frangi_response

for pid in ["c_091", "c_036", "c_050"]:
    img = cv2.imread("/root/oldphoto/indiv/data/img/%s.png" % pid, cv2.IMREAD_COLOR)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    resp = frangi_response(gray)
    h, w = resp.shape
    for q in (90, 95, 99):
        thr = np.percentile(resp, q)
        m = (resp > thr).astype(np.uint8) * 255
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
        n, lab, stats, _ = cv2.connectedComponentsWithStats(m, 8, cv2.CV_32S)
        big = sorted([tuple(stats[i]) for i in range(1, n)], key=lambda s: -s[4])[:4]
        print("\n%s q=%d  resp_max=%.3f thr=%.4f comps=%d area_pct=%.2f" % (
            pid, q, resp.max(), thr, n - 1, (m > 0).mean() * 100))
        for x, y, bw, bh, area in big:
            print("   bbox %dx%d area=%d bboxAR=%.1f | " % (bw, bh, area, max(bw, bh) / max(1, min(bw, bh))), end="")
            cnts, _ = cv2.findContours((lab == stats.tolist().index([x, y, bw, bh, area]) if False else (m > 0).astype(np.uint8) * 255), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    # 用 minAreaRect 单独测最大连通域
    thr = np.percentile(resp, 95)
    m = cv2.morphologyEx((resp > thr).astype(np.uint8) * 255, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, 8, cv2.CV_32S)
    if n > 1:
        i = 1 + int(np.argmax(stats[1:, 4]))
        mask_i = (lab == i).astype(np.uint8) * 255
        cnts, _ = cv2.findContours(mask_i, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        (cx, cy), (rw, rh), ang = cv2.minAreaRect(max(cnts, key=cv2.contourArea))
        L, S = max(rw, rh), max(1, min(rw, rh))
        print("  [minAreaRect largest] L=%.1f S=%.1f AR=%.1f span=%.2f" % (L, S, L / S, L / math.hypot(h, w)))
