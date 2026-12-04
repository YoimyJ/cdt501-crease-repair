#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""[EN] Second diagnostic: is the fill actually replacing pixels?
[中] 二级诊断：填充到底有没有替换像素？"""
import sys
sys.path.insert(0, "/root/oldphoto")
import inspect
import cv2
import numpy as np
from pipeline.step4_repair import ridge_mask, local_rebuild
import indiv.directional_fill as df
from indiv.crease_ridge import orient_field

print("MODULE FILE:", inspect.getsourcefile(df))
i = "c_036"
d0 = f"/root/oldphoto/indiv/out/A/{i}"
pre = cv2.imread(f"{d0}/01_pre.png")
mm = cv2.imread(f"{d0}/02a_mask_model.png", cv2.IMREAD_GRAYSCALE)
hard = cv2.imread(f"{d0}/02_mask_hard.png", cv2.IMREAD_GRAYSCALE)
ridge = cv2.bitwise_and(ridge_mask(mm), hard)
m = ridge > 0
th = orient_field(cv2.GaussianBlur(ridge.astype(np.float32) / 255.0, (0, 0), 3.0))

dt = cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, 5)
alpha = np.clip(dt / 2.0, 0, 1)[m]
print(f"alpha in band: mean={alpha.mean():.3f} frac==1={float((alpha>=0.999).mean()):.3f} "
      f"frac==0={float((alpha<=0.001).mean()):.3f}")

# [EN] what theta looks like along one scanline through the band
# [中] 穿过 band 的一条扫描线上的 theta
ys, xs = np.nonzero(m)
idx = np.argsort(-dt[m])[:5]
print("deepest band pixels (y,x,d):", [(int(ys[k]), int(xs[k]), round(float(dt[m][k]), 1)) for k in idx])
y0, x0 = int(ys[idx[0]]), int(xs[idx[0]])
print("theta deg at those:", [round(float(np.degrees(th[ys[k], xs[k]])), 1) for k in idx])

# [EN] compare a horizontal profile: pre vs A vs B(1D) across the crease
row = y0
cols = np.arange(max(0, x0 - 12), min(pre.shape[1], x0 + 13))
ca = local_rebuild(pre, ridge)
cb = df.directional_fill(pre, ridge, th)
print("col   pre  A2D  B1D   theta_deg  alpha")
for c in cols:
    print(f"{c:4d} {int(pre[row,c].mean()):5d} {int(ca[row,c].mean()):4d} {int(cb[row,c].mean()):4d}   "
          f"{np.degrees(th[row,c]):7.1f}   {np.clip(dt[row,c]/2,0,1):.2f}")

# [EN] sanity: what does a plain 2-D median do here
print("gx profile (pre) around band:", np.gradient(cv2.cvtColor(pre, cv2.COLOR_BGR2GRAY)[row, cols].astype(float)).round(1))
