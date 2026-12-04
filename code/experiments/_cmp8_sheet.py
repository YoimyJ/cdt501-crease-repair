#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""[EN] Build the 8-image team-vs-individual comparison sheet (3 columns, one row each).
[中] 生成 8 张图的"团队 vs 个人"对比图（3 列，一图一行）。"""
import os, sys
sys.path.insert(0, "/root/oldphoto")
import cv2
import numpy as np
from pipeline.step4_repair import ridge_mask

IDS = ["c_024", "c_030", "c_036", "c_046", "c_050", "c_086", "c_091", "c_095"]
A = "/root/oldphoto/out/show2"
B = "/root/oldphoto/indiv/out/IW8"
OUT = "/root/oldphoto/indiv/figures/cmp8"
os.makedirs(OUT, exist_ok=True)
H = 300


def dog_e(g):
    f = g.astype(np.float32)
    d = f - cv2.GaussianBlur(f, (0, 0), 1.2)
    return d * d


def fit(img, h=H):
    s = h / img.shape[0]
    return cv2.resize(img, (max(1, int(img.shape[1] * s)), h), interpolation=cv2.INTER_AREA)


rows, maxw = [], 0
for i in IDS:
    fin = cv2.imread(f"{A}/{i}/00_orig.png")
    fa = cv2.imread(f"{A}/{i}/07_final.png")
    pa = f"{B}/{i}/07_final.png"
    fb = cv2.imread(pa) if os.path.isfile(pa) else None
    if fb is None:
        print("MISSING IW:", i)
        continue
    src = cv2.resize(fin, (fa.shape[1], fa.shape[0]), interpolation=cv2.INTER_AREA)
    # [EN] per-image metrics on the step-4 canvas
    note = ""
    mm = cv2.imread(f"{A}/{i}/02a_mask_model.png", cv2.IMREAD_GRAYSCALE)
    hard = cv2.imread(f"{A}/{i}/02_mask_hard.png", cv2.IMREAD_GRAYSCALE)
    if mm is not None and hard is not None:
        ridge = cv2.bitwise_and(ridge_mask(mm), hard)
        m = ridge > 0
        if m.sum() > 0:
            pre = cv2.imread(f"{A}/{i}/01_pre.png")
            sa = cv2.imread(f"{A}/{i}/05_struct.png")
            sb = cv2.imread(f"{B}/{i}/05_struct.png")
            g0 = cv2.cvtColor(pre, cv2.COLOR_BGR2GRAY)
            ga = cv2.cvtColor(sa, cv2.COLOR_BGR2GRAY)
            gb = cv2.cvtColor(sb, cv2.COLOR_BGR2GRAY)
            eA = (1 - dog_e(ga)[m].mean() / dog_e(g0)[m].mean()) * 100
            eB = (1 - dog_e(gb)[m].mean() / dog_e(g0)[m].mean()) * 100
            note = f"R_E  {eA:.1f}% -> {eB:.1f}%   ({eB-eA:+.1f})"
        else:
            note = "no usable crease band (ridge = 0 px)"
    p1, p2, p3 = fit(src), fit(fa), fit(fb)
    gap = np.full((H, 10, 3), 255, np.uint8)
    row = np.hstack([p1, gap, p2, gap, p3])
    bar = np.full((54, row.shape[1], 3), 255, np.uint8)
    cv2.putText(bar, i, (10, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.95, (0, 0, 0), 2, cv2.LINE_AA)
    cv2.putText(bar, note, (150, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (60, 60, 60), 1, cv2.LINE_AA)
    cv2.putText(bar, "TEAM", (p1.shape[1] + 10 + p2.shape[1] // 2 - 34, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 160), 2, cv2.LINE_AA)
    cv2.putText(bar, "MINE", (p1.shape[1] + 20 + p2.shape[1] + p3.shape[1] // 2 - 34, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 120, 0), 2, cv2.LINE_AA)
    rows.append(np.vstack([bar, row]))
    maxw = max(maxw, row.shape[1])

sheet = []
for r in rows:
    if r.shape[1] < maxw:
        r = np.hstack([r, np.full((r.shape[0], maxw - r.shape[1], 3), 255, np.uint8)])
    sheet.append(r)
sheet = np.vstack(sheet)
cv2.putText(sheet, "input (left) / group baseline (middle) / IW-WK (right)", (10, sheet.shape[0] - 12),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (90, 90, 90), 1, cv2.LINE_AA)
cv2.imwrite(f"{OUT}/cmp8_all.jpg", sheet, [cv2.IMWRITE_JPEG_QUALITY, 92])
s = 2200 / sheet.shape[1]
cv2.imwrite(f"{OUT}/cmp8_all_small.jpg", cv2.resize(sheet, None, fx=s, fy=s, interpolation=cv2.INTER_AREA),
            [cv2.IMWRITE_JPEG_QUALITY, 92])
print("sheet", sheet.shape, "->", OUT)