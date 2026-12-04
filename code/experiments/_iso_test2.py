#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""[EN] Is the limit the noisy theta field? Compare per-pixel vs fixed direction.
[中] 瓶颈是方向场抖动吗？比较逐像素方向与固定单一方向。"""
import sys
sys.path.insert(0, "/root/oldphoto")
import cv2
import numpy as np
from pipeline.step4_repair import ridge_mask, local_rebuild
from indiv.crease_ridge import orient_field
import indiv.directional_fill as df


def grad(g, th, m):
    f = g.astype(np.float32)
    gx = cv2.Sobel(f, cv2.CV_32F, 1, 0, 3)
    gy = cv2.Sobel(f, cv2.CV_32F, 0, 1, 3)
    return np.abs(gx * np.cos(th) + gy * np.sin(th))[m]


def tg(g, th, m):
    """[EN] gradient along the tangent = texture preserved along the ridge.
    [中] 沿切向梯度 = 沿脊保留的纹理。"""
    f = g.astype(np.float32)
    gx = cv2.Sobel(f, cv2.CV_32F, 1, 0, 3)
    gy = cv2.Sobel(f, cv2.CV_32F, 0, 1, 3)
    return np.abs(-gx * np.sin(th) + gy * np.cos(th))[m]


def circ_mean(th, m):
    a = 4.0 * th[m]
    return 0.25 * float(np.arctan2(np.sin(a).mean(), np.cos(a).mean()))


for i in ["c_036", "c_050", "c_091"]:
    d0 = f"/root/oldphoto/indiv/out/A/{i}"
    pre = cv2.imread(f"{d0}/01_pre.png")
    mm = cv2.imread(f"{d0}/02a_mask_model.png", cv2.IMREAD_GRAYSCALE)
    hard = cv2.imread(f"{d0}/02_mask_hard.png", cv2.IMREAD_GRAYSCALE)
    ridge = cv2.bitwise_and(ridge_mask(mm), hard)
    m = ridge > 0
    th = orient_field(cv2.GaussianBlur(ridge.astype(np.float32) / 255.0, (0, 0), 3.0))
    thf = np.full_like(th, circ_mean(th, m))
    # [EN] heavy smoothing of the tensor orientation / [中] 对方向场做重平滑
    ths = cv2.GaussianBlur(th, (0, 0), 9.0)

    ca = local_rebuild(pre, ridge)
    c_pix = df.directional_fill(pre, ridge, th)
    c_fix = df.directional_fill(pre, ridge, thf)
    c_sm = df.directional_fill(pre, ridge, ths)

    g = {k: cv2.cvtColor(v, cv2.COLOR_BGR2GRAY) for k, v in
         [("pre", pre), ("A", ca), ("pix", c_pix), ("fix", c_fix), ("smooth", c_sm)]}
    print(f"--- {i}  fixed theta = {np.degrees(thf.flat[0]):.1f}deg")
    for k in ["pre", "A", "pix", "fix", "smooth"]:
        nn = grad(g[k], th, m).mean()
        tt = tg(g[k], th, m).mean()
        print(f"    {k:7s} normal={nn:6.2f}  tangent(texture)={tt:6.2f}")
