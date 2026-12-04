#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""[EN] 8-image comparison sheet, fixed grid: label column + 3 image cells per row.
[中] 8 张对比图，固定网格：左侧标签列 + 每行 3 张图。"""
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

CW, CH = 330, 380          # [EN] cell size / [中] 单元格尺寸
LW = 190                   # [EN] label column width / [中] 标签列宽
HEAD = 46                  # [EN] header height / [中] 表头高度
GAP = 6
WHITE = (255, 255, 255)


def cell(img):
    """[EN] letterbox into CW×CH, preserve aspect.
    [中] 等比缩放后居中放进 CW×CH，留白。"""
    h, w = img.shape[:2]
    s = min(CW / w, CH / h)
    r = cv2.resize(img, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
    out = np.full((CH, CW, 3), 255, np.uint8)
    y = (CH - r.shape[0]) // 2
    x = (CW - r.shape[1]) // 2
    out[y:y + r.shape[0], x:x + r.shape[1]] = r
    return out


def dog_e(g):
    f = g.astype(np.float32)
    d = f - cv2.GaussianBlur(f, (0, 0), 1.2)
    return d * d


def metric(i):
    mm = cv2.imread(f"{A}/{i}/02a_mask_model.png", cv2.IMREAD_GRAYSCALE)
    hard = cv2.imread(f"{A}/{i}/02_mask_hard.png", cv2.IMREAD_GRAYSCALE)
    if mm is None or hard is None:
        return "n/a", "n/a", None
    ridge = cv2.bitwise_and(ridge_mask(mm), hard)
    m = ridge > 0
    if m.sum() == 0:
        return "no band", "ridge = 0 px", None
    pre = cv2.imread(f"{A}/{i}/01_pre.png")
    sa = cv2.imread(f"{A}/{i}/05_struct.png")
    sb = cv2.imread(f"{B}/{i}/05_struct.png")
    if sb is None:
        return "n/a", "n/a", None
    g0 = cv2.cvtColor(pre, cv2.COLOR_BGR2GRAY)
    ga = cv2.cvtColor(sa, cv2.COLOR_BGR2GRAY)
    gb = cv2.cvtColor(sb, cv2.COLOR_BGR2GRAY)
    eA = (1 - dog_e(ga)[m].mean() / dog_e(g0)[m].mean()) * 100
    eB = (1 - dog_e(gb)[m].mean() / dog_e(g0)[m].mean()) * 100
    return f"{eA:.1f}%", f"{eB:.1f}%", eB - eA


rows = []
# [EN] header
head = np.full((HEAD, LW + 3 * CW + 2 * GAP, 3), 255, np.uint8)
cv2.putText(head, "image", (8, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 0, 0), 1, cv2.LINE_AA)
for k, t in enumerate(["input", "group baseline", "individual IW-WK"]):
    x = LW + k * (CW + GAP)
    cv2.putText(head, t, (x + 8, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 0, 0), 2 if k == 2 else 1, cv2.LINE_AA)
    cv2.line(head, (x, HEAD - 4), (x + CW, HEAD - 4), (0, 0, 0), 1)
rows.append(head)

for i in IDS:
    eA, eB, d = metric(i)
    fin = cv2.imread(f"{A}/{i}/00_orig.png")
    fa = cv2.imread(f"{A}/{i}/07_final.png")
    fb = cv2.imread(f"{B}/{i}/07_final.png")
    src = cv2.resize(fin, (fa.shape[1], fa.shape[0]), interpolation=cv2.INTER_AREA)
    lab = np.full((CH, LW, 3), 255, np.uint8)
    cv2.putText(lab, i, (8, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (0, 0, 0), 2, cv2.LINE_AA)
    cv2.putText(lab, "R_E team", (8, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (90, 90, 90), 1, cv2.LINE_AA)
    cv2.putText(lab, eA, (8, 92), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 150), 1, cv2.LINE_AA)
    cv2.putText(lab, "R_E mine", (8, 128), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (90, 90, 90), 1, cv2.LINE_AA)
    cv2.putText(lab, eB, (8, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 110, 0), 1, cv2.LINE_AA)
    if d is not None:
        col = (0, 110, 0) if d >= 0 else (0, 0, 180)
        cv2.putText(lab, f"delta {d:+.1f}", (8, 190), cv2.FONT_HERSHEY_SIMPLEX, 0.52, col, 1, cv2.LINE_AA)
    sep = np.full((CH, GAP, 3), 255, np.uint8)
    row = np.hstack([lab, cell(src), sep, cell(fa), sep, cell(fb)])
    rows.append(row)
    rows.append(np.full((10, row.shape[1], 3), 235, np.uint8))

sheet = np.vstack(rows)
cv2.imwrite(f"{OUT}/cmp8_grid.jpg", sheet, [cv2.IMWRITE_JPEG_QUALITY, 93])
s = 1400 / sheet.shape[1]
cv2.imwrite(f"{OUT}/cmp8_grid_small.jpg", cv2.resize(sheet, None, fx=s, fy=s, interpolation=cv2.INTER_AREA),
            [cv2.IMWRITE_JPEG_QUALITY, 93])
print("sheet", sheet.shape)