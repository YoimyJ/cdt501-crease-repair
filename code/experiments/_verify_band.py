#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""[EN] Copy 8 images, verify the mounted module, dump band overlays.
[中] 复制 8 张图、验证挂载模块、导出 band 叠加图。"""
import os, sys, time, json, shutil
sys.path.insert(0, "/root/oldphoto")
import cv2
import numpy as np
from indiv.crease_ridge import detect, frangi_response, band_from_response, orient_field

ROOT = "/root/oldphoto"
IDS = ["c_024", "c_030", "c_036", "c_046", "c_050", "c_086", "c_091", "c_095"]
IMG = os.path.join(ROOT, "indiv/data/img")
FIG = os.path.join(ROOT, "indiv/figures")
os.makedirs(IMG, exist_ok=True)
os.makedirs(FIG, exist_ok=True)

rows = []
for pid in IDS:
    src = os.path.join(ROOT, "out/show2", pid, "01_pre.png")
    dst = os.path.join(IMG, pid + ".png")
    if not os.path.isfile(src):
        print("MISSING SRC", pid); continue
    if not os.path.isfile(dst):
        shutil.copy(src, dst)
    img = cv2.imread(dst, cv2.IMREAD_COLOR)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    t0 = time.time()
    resp = frangi_response(gray)
    band = band_from_response(resp)
    theta = orient_field(resp)
    sec = time.time() - t0
    pct = float((band > 0).mean() * 100)
    ov = img.copy()
    ov[band > 0] = (0.45 * ov[band > 0] + 0.55 * np.array([0, 0, 255])).astype(np.uint8)
    cv2.imwrite(os.path.join(FIG, "band_" + pid + ".jpg"), ov, [cv2.IMWRITE_JPEG_QUALITY, 88])
    rows.append(dict(id=pid, shape=list(img.shape[:2]), band_pct=round(pct, 3), sec=round(sec, 2)))
    print(pid, "band %.3f%%  %.2fs" % (pct, sec))

json.dump(rows, open(os.path.join(ROOT, "indiv/metrics/band_check.json"), "w"), indent=2)
print("TOTAL", len(rows))
