#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""[EN] Isolated filler test on the same input, ridge and theta.
[中] 同一输入、同一 ridge、同一 theta 下隔离比较两种填充器。"""
import sys
sys.path.insert(0, "/root/oldphoto")
import cv2
import numpy as np
from pipeline.step4_repair import ridge_mask, local_rebuild
from indiv.crease_ridge import orient_field
from indiv.directional_fill import directional_fill


def grad(g, th, m):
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
    th = orient_field(cv2.GaussianBlur(ridge.astype(np.float32) / 255.0, (0, 0), 3.0))

    ca = local_rebuild(pre, ridge)
    cb = directional_fill(pre, ridge, th)

    ga = cv2.cvtColor(ca, cv2.COLOR_BGR2GRAY)
    gb = cv2.cvtColor(cb, cv2.COLOR_BGR2GRAY)
    g0 = cv2.cvtColor(pre, cv2.COLOR_BGR2GRAY)

    pa, pb, p0 = grad(ga, th, m), grad(gb, th, m), grad(g0, th, m)
    print(f"--- {i}  band={int(m.sum())}")
    print(f"    pre   med={np.median(p0):6.1f} mean={p0.mean():6.1f} p90={np.percentile(p0,90):6.1f}")
    print(f"    A(2D) med={np.median(pa):6.1f} mean={pa.mean():6.1f} p90={np.percentile(pa,90):6.1f}")
    print(f"    B(1D) med={np.median(pb):6.1f} mean={pb.mean():6.1f} p90={np.percentile(pb,90):6.1f}")
    # [EN] where does B still hurt? report the worst 5% location class
    # [中] B 在哪还差？取最差 5% 像素的分布
    print(f"    B vs A mean ratio = {pb.mean()/pa.mean():.2f}")
    print(f"    |B-A| px changed = {int((np.abs(ga.astype(int)-gb.astype(int))>2).sum())}")
