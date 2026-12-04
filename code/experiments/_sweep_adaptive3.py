#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""[EN] Final candidate test: iter2/iter3, cost, in-band dE00, visual strips.
[中] 终版候选：迭代次数、耗时、带内 ΔE00、出图。"""
import sys, time, os
sys.path.insert(0, "/root/oldphoto")
import cv2
import numpy as np
from pipeline.step4_repair import ridge_mask, local_rebuild
from indiv.crease_ridge import orient_field

IDS = ["c_030", "c_036", "c_046", "c_050", "c_086", "c_091", "c_095"]
ROOT = "/root/oldphoto/out/show2"
OUT = "/root/oldphoto/indiv/figures/iter"
os.makedirs(OUT, exist_ok=True)


def dog_e(g):
    f = g.astype(np.float32)
    d = f - cv2.GaussianBlur(f, (0, 0), 1.2)
    return d * d


def ngrad(g, th):
    f = g.astype(np.float32)
    gx = cv2.Sobel(f, cv2.CV_32F, 1, 0, 3)
    gy = cv2.Sobel(f, cv2.CV_32F, 0, 1, 3)
    return np.abs(gx * np.cos(th) + gy * np.sin(th))


def lab_de(a, b):
    la = cv2.cvtColor(a, cv2.COLOR_BGR2LAB).astype(np.float32)
    lb = cv2.cvtColor(b, cv2.COLOR_BGR2LAB).astype(np.float32)
    return np.abs(la - lb).mean(axis=2)


def it(p, r, n, tail=True):
    o = local_rebuild(p, r)
    for _ in range(n - 1):
        o = local_rebuild(o, r)
    return o


VAR = [("A", lambda p, r: local_rebuild(p, r)),
       ("iter2", lambda p, r: it(p, r, 2)),
       ("iter3", lambda p, r: it(p, r, 3)),
       ("iter4", lambda p, r: it(p, r, 4))]

print(f"{'var':7s} " + " ".join(f"{i[-3:]:>11s}" for i in IDS) + "   meanE  meanN  ms     out")
res = {}
for name, fn in VAR:
    Rs, Ns, ms, outs, dEs = [], [], [], [], []
    for i in IDS:
        d0 = f"{ROOT}/{i}"
        pre = cv2.imread(f"{d0}/01_pre.png")
        mm = cv2.imread(f"{d0}/02a_mask_model.png", cv2.IMREAD_GRAYSCALE)
        hard = cv2.imread(f"{d0}/02_mask_hard.png", cv2.IMREAD_GRAYSCALE)
        ridge = cv2.bitwise_and(ridge_mask(mm), hard)
        m = ridge > 0
        th = cv2.GaussianBlur(orient_field(cv2.GaussianBlur(ridge.astype(np.float32) / 255.0, (0, 0), 3.0)), (0, 0), 9.0)
        t0 = time.time()
        o = fn(pre, ridge)
        ms.append((time.time() - t0) * 1000)
        g0 = cv2.cvtColor(pre, cv2.COLOR_BGR2GRAY)
        g1 = cv2.cvtColor(o, cv2.COLOR_BGR2GRAY)
        Rs.append((1 - dog_e(g1)[m].mean() / dog_e(g0)[m].mean()) * 100)
        Ns.append((1 - ngrad(g1, th)[m].mean() / ngrad(g0, th)[m].mean()) * 100)
        outs.append(int((np.abs(o.astype(np.int16) - pre.astype(np.int16)).max(axis=2)[~m] > 0).sum()))
        dEs.append(lab_de(o, pre)[m].mean())
        if name in ("iter2", "iter3"):
            # [EN] 3-panel strip: input / A / variant, cropped to band bbox
            b = m.astype(np.uint8) * 255
            b = cv2.dilate(b, np.ones((41, 41), np.uint8))
            ys, xs = np.where(b > 0)
            y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
            strip = np.hstack([pre[y0:y1, x0:x1], local_rebuild(pre, ridge)[y0:y1, x0:x1], o[y0:y1, x0:x1]])
            if strip.shape[1] > 1800:
                s = 1800 / strip.shape[1]
                strip = cv2.resize(strip, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
            cv2.imwrite(f"{OUT}/{i}_{name}.jpg", strip, [cv2.IMWRITE_JPEG_QUALITY, 94])
        res[(name, i)] = (Rs[-1], Ns[-1], dEs[-1])
    print(f"{name:7s} " + " ".join(f"{a:5.1f}/{b:5.1f}" for a, b in zip(Rs, Ns)) +
          f"  {np.mean(Rs):5.2f}  {np.mean(Ns):5.2f} {np.mean(ms):5.0f} {sum(outs)}")
    print(f"{'  dE_in':7s} " + " ".join(f"{x:11.2f}" for x in dEs))

# [EN] dominant width stats per image, to justify where iteration pays off
print("\nwidth d: median/p90/max, band px")
for i in IDS:
    d0 = f"{ROOT}/{i}"
    mm = cv2.imread(f"{d0}/02a_mask_model.png", cv2.IMREAD_GRAYSCALE)
    hard = cv2.imread(f"{d0}/02_mask_hard.png", cv2.IMREAD_GRAYSCALE)
    ridge = cv2.bitwise_and(ridge_mask(mm), hard)
    m = ridge.astype(np.uint8)
    dist = cv2.distanceTransform(m, cv2.DIST_L2, 5)
    v = 2 * dist[dist > 0]
    print(f"  {i}: {np.median(v):4.2f} / {np.percentile(v, 90):4.2f} / {v.max():5.2f}   {int(m.sum())}")
    np.save(f"{OUT}/{i}_d.npy", v)