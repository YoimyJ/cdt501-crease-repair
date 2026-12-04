#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""[EN] Where does the residual step live? Layer the band by distance-to-edge.
[中] 残影住在哪？按"到带边距离"分层统计。"""
import sys
sys.path.insert(0, "/root/oldphoto")
import cv2
import numpy as np
from pipeline.step4_repair import ridge_mask, local_rebuild


def ng(g, th, m):
    f = g.astype(np.float32)
    gx = cv2.Sobel(f, cv2.CV_32F, 1, 0, 3)
    gy = cv2.Sobel(f, cv2.CV_32F, 0, 1, 3)
    return np.abs(gx * np.cos(th) + gy * np.sin(th))[m]


for i in ["c_036", "c_050", "c_091"]:
    d0 = f"/root/oldphoto/indiv/out/A/{i}"
    pre = cv2.imread(f"{d0}/01_pre.png")
    mm = cv2.imread(f"{d0}/02a_mask_model.png", cv2.IMREAD_GRAYSCALE)
    hard = cv2.imread(f"{d0}/02_mask_hard.png", cv2.IMREAD_GRAYSCALE)
    ridge = cv2.bitwise_and(ridge_mask(mm), hard)
    m = ridge > 0
    from indiv.crease_ridge import orient_field
    th = orient_field(cv2.GaussianBlur(ridge.astype(np.float32) / 255.0, (0, 0), 3.0))

    # [EN] theta is unreliable right at the rim, so evaluate with a smoothed field
    # [中] 带边处方向不可靠，评估统一用平滑方向场
    ths = cv2.GaussianBlur(th, (0, 0), 9.0)
    dt = cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, 5)

    # [EN] how much of the residual sits in the outermost pixels?
    # [中] 残影有多少落在最外一两圈像素？
    print(f"--- {i}  band={int(m.sum())}")
    for tag, k in [("A 2D median", 0), ("dilate1+2D", 1), ("dilate2+2D", 2), ("dilate3+2D", 3)]:
        rg = ridge if k == 0 else cv2.bitwise_and(
            cv2.dilate(ridge, np.ones((2 * k + 1, 2 * k + 1), np.uint8)), hard)
        cand = local_rebuild(pre, rg)
        if k:
            # [EN] composite outside the original band too, else gain is invisible
            # [中] 原带之外也要合成，否则收益看不到
            out = cand.copy()
            out[ridge > 0] = cand[ridge > 0]
            g = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
        else:
            out = np.where(m[:, :, None], cand, pre)
            g = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
        v = ng(g, ths, m)
        print(f"    {tag:12s} mean={v.mean():6.2f} med={np.median(v):5.2f} p90={np.percentile(v,90):6.2f}")

    # [EN] layered residual of the baseline / [中] 基线残影按距离分层
    out0 = np.where(m[:, :, None], local_rebuild(pre, ridge), pre)
    v0 = ng(cv2.cvtColor(out0, cv2.COLOR_BGR2GRAY), ths, m)
    for lo, hi in [(0, 1), (1, 2), (2, 3), (3, 99)]:
        sel = (dt[m] >= lo) & (dt[m] < hi)
        if sel.sum():
            print(f"    rim d in [{lo},{hi}) px: n={int(sel.sum()):6d}  "
                  f"mean={v0[sel].mean():6.2f}  share_of_sum={v0[sel].sum()/v0.sum()*100:5.1f}%")
