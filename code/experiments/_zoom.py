#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""[EN] Tight 3x zoom on the crease region: A | IW side by side.
[中] 折痕区紧裁 3 倍放大对比：A 对 IW。"""
import os, sys
sys.path.insert(0, "/root/oldphoto")
import cv2
import numpy as np
from pipeline.step4_repair import ridge_mask

IDS = ["c_036", "c_046", "c_095", "c_091"]
A = "/root/oldphoto/out/show2"
B = "/root/oldphoto/indiv/out/IW"
OUT = "/root/oldphoto/indiv/figures/zoom"
os.makedirs(OUT, exist_ok=True)

for i in IDS:
    fa = cv2.imread(f"{A}/{i}/07_final.png")
    fb = cv2.imread(f"{B}/{i}/07_final.png")
    mm = cv2.imread(f"{A}/{i}/02a_mask_model.png", cv2.IMREAD_GRAYSCALE)
    hard = cv2.imread(f"{A}/{i}/02_mask_hard.png", cv2.IMREAD_GRAYSCALE)
    ridge = cv2.bitwise_and(ridge_mask(mm), hard)
    ys, xs = np.where(ridge > 0)
    cy, cx = int(ys.mean()), int(xs.mean())
    h = 260
    y0, y1 = max(0, cy - h), min(fa.shape[0], cy + h)
    x0, x1 = max(0, cx - h), min(fa.shape[1], cx + h)
    ca = cv2.resize(fa[y0:y1, x0:x1], None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
    cb = cv2.resize(fb[y0:y1, x0:x1], None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
    gap = np.full((ca.shape[0], 10, 3), 255, np.uint8)
    pair = np.hstack([ca, gap, cb])
    cv2.putText(pair, "group (A)", (12, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(pair, "group (A)", (12, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(pair, "individual (IW-WK)", (ca.shape[1] + 22, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(pair, "individual (IW-WK)", (ca.shape[1] + 22, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 1, cv2.LINE_AA)
    s = 1700 / pair.shape[1]
    pair = cv2.resize(pair, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    cv2.imwrite(f"{OUT}/{i}_zoom.jpg", pair, [cv2.IMWRITE_JPEG_QUALITY, 95])
    print(i, "saved", pair.shape)