#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""[EN] PPT visual: tight crop 4x, group | individual | amplified difference heatmap.
[中] PPT 用可视化：折痕区 4 倍紧裁，团队 | 个人 | 放大差异热图。"""
import os, sys
sys.path.insert(0, "/root/oldphoto")
import cv2
import numpy as np
from pipeline.step4_repair import ridge_mask

IDS = ["c_046", "c_091", "c_036", "c_050"]
A = "/root/oldphoto/out/show2"
B = "/root/oldphoto/indiv/out/IW8"
OUT = "/root/oldphoto/indiv/figures/visdiff"
os.makedirs(OUT, exist_ok=True)

for i in IDS:
    a = cv2.imread(f"{A}/{i}/05_struct.png")
    b = cv2.imread(f"{B}/{i}/05_struct.png")
    mm = cv2.imread(f"{A}/{i}/02a_mask_model.png", cv2.IMREAD_GRAYSCALE)
    hard = cv2.imread(f"{A}/{i}/02_mask_hard.png", cv2.IMREAD_GRAYSCALE)
    ridge = cv2.bitwise_and(ridge_mask(mm), hard)
    ys, xs = np.where(ridge > 0)
    if len(ys) == 0:
        print("no band", i)
        continue
    # [EN] bounding box of the crease band with padding / [中] 折痕带外接框并外扩
    pad = 55
    y0, y1 = max(0, int(ys.min()) - pad), min(a.shape[0], int(ys.max()) + pad)
    x0, x1 = max(0, int(xs.min()) - pad), min(a.shape[1], int(xs.max()) + pad)
    ca, cb = a[y0:y1, x0:x1], b[y0:y1, x0:x1]

    d = np.abs(cb.astype(np.int16) - ca.astype(np.int16)).max(2).astype(np.float32)
    dv = np.clip(d * 8, 0, 255).astype(np.uint8)
    heat = cv2.applyColorMap(dv, cv2.COLORMAP_TURBO)
    gray = cv2.cvtColor(ca, cv2.COLOR_BGR2GRAY)
    mix = cv2.addWeighted(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), 0.35, heat, 0.65, 0)

    z = 4 if max(ca.shape[:2]) < 400 else 3
    ca2 = cv2.resize(ca, None, fx=z, fy=z, interpolation=cv2.INTER_CUBIC)
    cb2 = cv2.resize(cb, None, fx=z, fy=z, interpolation=cv2.INTER_CUBIC)
    cc2 = cv2.resize(mix, None, fx=z, fy=z, interpolation=cv2.INTER_CUBIC)
    gap = np.full((ca2.shape[0], 12, 3), 255, np.uint8)
    row = np.hstack([ca2, gap, cb2, gap, cc2])

    head = np.full((58, row.shape[1], 3), 255, np.uint8)
    for k, txt in enumerate(["group baseline", "individual IW-WK", "difference x8"]):
        x = k * (ca2.shape[1] + 12) + 10
        cv2.putText(head, txt, (x, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(head, txt, (x, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 1, cv2.LINE_AA)
    fig = np.vstack([head, row])
    s = 1900 / fig.shape[1]
    if s < 1:
        fig = cv2.resize(fig, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    cv2.imwrite(f"{OUT}/{i}_visdiff.jpg", fig, [cv2.IMWRITE_JPEG_QUALITY, 95])
    print(i, fig.shape, "band_px", int((ridge > 0).sum()), "maxdiff", int(d.max()), "meandiff", round(float(d.mean()), 2))