#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""[EN] Per-image 3x zoom pair (group | individual) for all eight crease images.
[中] 8 张逐图 3 倍放大并排（团队 | 个人）。"""
import os, sys
sys.path.insert(0, "/root/oldphoto")
import cv2
import numpy as np
from pipeline.step4_repair import ridge_mask

IDS = ["c_024", "c_030", "c_036", "c_046", "c_050", "c_086", "c_091", "c_095"]
A = "/root/oldphoto/out/show2"
B = "/root/oldphoto/indiv/out/IW8"
OUT = "/root/oldphoto/indiv/figures/zoom8"
os.makedirs(OUT, exist_ok=True)

for i in IDS:
    fa = cv2.imread(f"{A}/{i}/07_final.png")
    fb = cv2.imread(f"{B}/{i}/07_final.png")
    mm = cv2.imread(f"{A}/{i}/02a_mask_model.png", cv2.IMREAD_GRAYSCALE)
    hard = cv2.imread(f"{A}/{i}/02_mask_hard.png", cv2.IMREAD_GRAYSCALE)
    if mm is None or fb is None:
        print("skip", i); continue
    ridge = cv2.bitwise_and(ridge_mask(mm), hard)
    ys, xs = np.where(ridge > 0)
    if len(ys) == 0:
        # [EN] no band: just do the whole frame at 2x / [中] 无带：整图上 2 倍
        ca, cb = fa, fb
        zoom = 2
    else:
        cy, cx = int(ys.mean()), int(xs.mean())
        h = 260
        y0, y1 = max(0, cy - h), min(fa.shape[0], cy + h)
        x0, x1 = max(0, cx - h), min(fa.shape[1], cx + h)
        ca, cb = fa[y0:y1, x0:x1], fb[y0:y1, x0:x1]
        zoom = 3
    ca = cv2.resize(ca, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_CUBIC)
    cb = cv2.resize(cb, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_CUBIC)
    gap = np.full((ca.shape[0], 10, 3), 255, np.uint8)
    pair = np.hstack([ca, gap, cb])
    cv2.putText(pair, "group", (12, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(pair, "group", (12, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(pair, "individual", (ca.shape[1] + 22, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(pair, "individual", (ca.shape[1] + 22, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 1, cv2.LINE_AA)
    s = 1700 / pair.shape[1]
    pair = cv2.resize(pair, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    cv2.imwrite(f"{OUT}/{i}_pair.jpg", pair, [cv2.IMWRITE_JPEG_QUALITY, 95])
    print(i, pair.shape)