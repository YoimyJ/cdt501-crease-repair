#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""[EN] Visual check: is a large adaptive kernel acceptable, or does it kill structure?
[中] 视觉检查：大核自适应是否可接受，还是会糊掉结构？"""
import sys
sys.path.insert(0, "/root/oldphoto")
import cv2
import numpy as np
from pipeline.step4_repair import ridge_mask, local_rebuild
from indiv.crease_ridge import orient_field

OUT = "/root/oldphoto/indiv/figures/adapt"
import os
os.makedirs(OUT, exist_ok=True)


def tag(img, text):
    o = img.copy()
    cv2.rectangle(o, (0, 0), (o.shape[1], 30), (0, 0, 0), -1)
    cv2.putText(o, text, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return o


for i in ["c_036", "c_050", "c_091"]:
    d0 = f"/root/oldphoto/indiv/out/A/{i}"
    pre = cv2.imread(f"{d0}/01_pre.png")
    mm = cv2.imread(f"{d0}/02a_mask_model.png", cv2.IMREAD_GRAYSCALE)
    hard = cv2.imread(f"{d0}/02_mask_hard.png", cv2.IMREAD_GRAYSCALE)
    ridge = cv2.bitwise_and(ridge_mask(mm), hard)
    m = ridge > 0

    o1 = np.where(m[:, :, None], local_rebuild(pre, ridge), pre)
    big = cv2.medianBlur(pre, 41)
    ob = np.where(m[:, :, None], big, pre)

    # [EN] crop around the widest part of the band / [中] 裁到带最宽处
    dt = cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, 5)
    y0, x0 = np.unravel_index(np.argmax(np.where(m, dt, 0)), dt.shape)
    pad = 90
    box = (max(0, x0 - pad), max(0, y0 - pad),
           min(pre.shape[1], x0 + pad), min(pre.shape[0], y0 + pad))

    panels = []
    for img, txt in ((pre, f"{i} input"), (o1, "A  fixed k<=15"), (ob, "med41 in band")):
        p = img[box[1]:box[3], box[0]:box[2]]
        p = cv2.resize(p, None, fx=2.2, fy=2.2, interpolation=cv2.INTER_NEAREST)
        panels.append(tag(p, txt))
    h = min(p.shape[0] for p in panels)
    cv2.imwrite(f"{OUT}/{i}_adapt.png", np.hstack([p[:h] for p in panels]))
    print("wrote", f"{OUT}/{i}_adapt.png")
