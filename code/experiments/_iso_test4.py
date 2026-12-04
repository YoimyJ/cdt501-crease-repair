#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""[EN] Does a second residual pass beat the single group pass?
[中] 二次残差补强能否超过团队单次重建？"""
import sys
sys.path.insert(0, "/root/oldphoto")
import cv2
import numpy as np
from pipeline.step4_repair import ridge_mask, local_rebuild
from indiv.crease_ridge import orient_field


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
    th = cv2.GaussianBlur(orient_field(cv2.GaussianBlur(ridge.astype(np.float32) / 255.0, (0, 0), 3.0)),
                          (0, 0), 9.0)
    print(f"--- {i}")

    # [EN] baseline: one group pass / [中] 基线：团队单次
    o1 = np.where(m[:, :, None], local_rebuild(pre, ridge), pre)
    print(f"    pass1            {ng(cv2.cvtColor(o1, cv2.COLOR_BGR2GRAY), th, m).mean():6.2f}")

    # [EN] iterate the same rebuild on its own output / [中] 在自身输出上再迭代
    cur = o1
    for k in (2, 3):
        cur = np.where(m[:, :, None], np.where(
            m[:, :, None], local_rebuild(cur, ridge), cur), cur)
        print(f"    pass{k} (same band) {ng(cv2.cvtColor(cur, cv2.COLOR_BGR2GRAY), th, m).mean():6.2f}")

    # [EN] one strong large-kernel median restricted to the band
    # [中] 带内一次大核中值
    for ksz in (21, 31, 41):
        big = cv2.medianBlur(pre, ksz)
        ob = np.where(m[:, :, None], big, pre)
        print(f"    median {ksz:2d} only     {ng(cv2.cvtColor(ob, cv2.COLOR_BGR2GRAY), th, m).mean():6.2f}")

    # [EN] residual-guided: only pixels whose normal gradient is still high
    # [中] 残差引导：只补法向梯度仍高的像素
    g1 = cv2.cvtColor(o1, cv2.COLOR_BGR2GRAY)
    v = np.zeros_like(g1, dtype=np.float32)
    f = g1.astype(np.float32)
    gx = cv2.Sobel(f, cv2.CV_32F, 1, 0, 3)
    gy = cv2.Sobel(f, cv2.CV_32F, 0, 1, 3)
    v = np.abs(gx * np.cos(th) + gy * np.sin(th))
    for pct in (60, 75, 90):
        hot = ((v >= np.percentile(v[m], pct)) & m).astype(np.uint8)
        hot = cv2.dilate(hot, np.ones((5, 5), np.uint8))
        hot = cv2.bitwise_and(hot, ridge)
        big = cv2.medianBlur(o1, 31)
        oh = o1.copy()
        oh[hot > 0] = big[hot > 0]
        g = cv2.cvtColor(oh, cv2.COLOR_BGR2GRAY)
        print(f"    hot p{pct} + med31   {ng(g, th, m).mean():6.2f}  hot_px={int((hot>0).sum())}")
