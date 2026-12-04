#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""[EN] Two 4-row sheets: group result | individual result, no input column.
[中] 两张 4 行对照表：团队结果 | 个人结果，不含原图列。"""
import os, sys
sys.path.insert(0, "/root/oldphoto")
import cv2
import numpy as np

IDS = ["c_024", "c_030", "c_036", "c_046", "c_050", "c_086", "c_091", "c_095"]
DELTA = {"c_024": "no band", "c_030": "-0.1", "c_036": "+1.9", "c_046": "+7.6",
         "c_050": "+1.6", "c_086": "+0.2", "c_091": "+11.2", "c_095": "+10.2"}
A = "/root/oldphoto/out/show2"
B = "/root/oldphoto/indiv/out/IW8"
OUT = "/root/oldphoto/indiv/figures/cmp8"
os.makedirs(OUT, exist_ok=True)

LW, CW, CH, GAP, HEAD = 168, 470, 560, 8, 52


def cell(p):
    im = cv2.imread(p)
    if im is None:
        return np.full((CH, CW, 3), 235, np.uint8)
    h, w = im.shape[:2]
    s = min(CW / w, CH / h)
    im = cv2.resize(im, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
    out = np.full((CH, CW, 3), 245, np.uint8)
    y = (CH - im.shape[0]) // 2
    x = (CW - im.shape[1]) // 2
    out[y:y + im.shape[0], x:x + im.shape[1]] = im
    return out


for si, group in enumerate([IDS[:4], IDS[4:]]):
    W = LW + 2 * CW + GAP
    head = np.full((HEAD, W, 3), 255, np.uint8)
    cv2.putText(head, "image", (8, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.putText(head, "group baseline", (LW + 8, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2, cv2.LINE_AA)
    cv2.putText(head, "individual IW-WK", (LW + CW + GAP + 8, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2, cv2.LINE_AA)
    rows = [head]
    for i in group:
        a, b = cell(f"{A}/{i}/07_final.png"), cell(f"{B}/{i}/07_final.png")
        lab = np.full((CH, LW, 3), 255, np.uint8)
        cv2.putText(lab, i, (6, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 0, 0), 2, cv2.LINE_AA)
        cv2.putText(lab, f"dR_E {DELTA[i]}", (6, 78), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
        rows.append(np.hstack([lab, a, np.full((CH, GAP, 3), 255, np.uint8), b]))
        rows.append(np.full((4, W, 3), 200, np.uint8))
    sheet = np.vstack(rows[:-1])
    cv2.imwrite(f"{OUT}/cmp8_AB_{si+1}.jpg", sheet, [cv2.IMWRITE_JPEG_QUALITY, 95])
    print(f"AB_{si+1}", sheet.shape)