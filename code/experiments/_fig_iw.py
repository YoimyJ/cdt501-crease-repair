#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""[EN] Report figures for IW-WK: 3-panel final strips + changed-pixel map.
[中] 报告配图：最终输出三联 + 变更像素图。"""
import os
import cv2
import numpy as np

IDS = ["c_036", "c_050", "c_091", "c_046"]
A = "/root/oldphoto/out/show2"
B = "/root/oldphoto/indiv/out/IW"
OUT = "/root/oldphoto/indiv/figures/iw"
os.makedirs(OUT, exist_ok=True)


def rd(d, n):
    p = os.path.join(d, n)
    return cv2.imread(p) if os.path.isfile(p) else None


for i in IDS:
    src = rd(f"{A}/{i}", "00_orig.png")
    fa = rd(f"{A}/{i}", "07_final.png")
    fb = rd(f"{B}/{i}", "07_final.png")
    if src is None or fa is None or fb is None:
        print("skip", i, src is not None, fa is not None, fb is not None); continue
    h, w = fa.shape[:2]
    # [EN] align: 00_orig is padded canvas, 07_final is cropped -> crop orig to match centre
    src = cv2.resize(src, (w, h), interpolation=cv2.INTER_AREA) if src.shape[:2] != (h, w) else src
    gap = np.full((h, 6, 3), 255, np.uint8)
    strip = np.hstack([src, gap, fa, gap, fb])
    s = 2100 / strip.shape[1]
    strip = cv2.resize(strip, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    cv2.imwrite(f"{OUT}/{i}_IW3.png", strip)

    # [EN] changed-pixel map: where IW differs from baseline (magnified), red over input
    diff = np.abs(fb.astype(np.int16) - fa.astype(np.int16)).max(axis=2)
    hot = diff > 6
    vis = fa.copy()
    vis[hot] = (0.45 * vis[hot] + 0.55 * np.array([0, 0, 255])).astype(np.uint8)
    gap = np.full((h, 6, 3), 255, np.uint8)
    m = np.hstack([fa, gap, vis])
    s = 1400 / m.shape[1]
    m = cv2.resize(m, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    cv2.imwrite(f"{OUT}/{i}_delta.png", m)
    print(i, "changed px", int(hot.sum()), "ratio %.3f%%" % (100.0 * hot.mean()))
print("done ->", OUT)