#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""[EN] Diagnose ridge width and normal-field smoothness. / [中] 诊断脊宽与法向场平滑度。"""
import sys
sys.path.insert(0, "/root/oldphoto")
import cv2
import numpy as np
from pipeline.step4_repair import ridge_mask
from indiv.crease_ridge import orient_field

for i in ["c_036", "c_050", "c_091"]:
    d0 = f"/root/oldphoto/indiv/out/A/{i}"
    mm = cv2.imread(f"{d0}/02a_mask_model.png", cv2.IMREAD_GRAYSCALE)
    hard = cv2.imread(f"{d0}/02_mask_hard.png", cv2.IMREAD_GRAYSCALE)
    ridge = cv2.bitwise_and(ridge_mask(mm), hard)
    m = ridge > 0
    dt = cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, 5)
    g = cv2.GaussianBlur(ridge.astype(np.float32) / 255.0, (0, 0), 3.0)
    th = orient_field(g)
    print(f"--- {i}  ridge_px={int(m.sum())}  halfwidth med={np.median(dt[m]):.1f} "
          f"p90={np.percentile(dt[m],90):.1f} max={dt.max():.1f}")
    print(f"    theta std={np.degrees(th[m].std()):.1f}deg  "
          f"mean_abs_dtheta_dx={np.degrees(np.abs(np.diff(th,axis=1))[m[:,1:]]).mean():.2f}deg/px")
    # [EN] how strong is the step the band actually straddles
    gray = cv2.cvtColor(cv2.imread(f"{d0}/05_struct.png"), cv2.COLOR_BGR2GRAY).astype(np.float32)
    c, s = np.cos(th), np.sin(th)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, 3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, 3)
    gn = np.abs(gx * c + gy * s)
    print(f"    in-band |normal grad| med={np.median(gn[m]):.1f} p90={np.percentile(gn[m],90):.1f}")
    # [EN] a perfect fill would make p1 and p2 identical; check current ref spread
    t = np.clip(dt + 2.0, 1, 15).astype(np.float32)
    X, Y = np.meshgrid(np.arange(gray.shape[1], dtype=np.float32),
                       np.arange(gray.shape[0], dtype=np.float32))
    img = cv2.imread(f"{d0}/05_struct.png").astype(np.float32)
    p1 = cv2.remap(img, X + t * c, Y + t * s, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    p2 = cv2.remap(img, X - t * c, Y - t * s, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    sp = np.abs(p1 - p2).max(axis=2)
    print(f"    |flank1-flank2| med={np.median(sp[m]):.1f} p90={np.percentile(sp[m],90):.1f}")
