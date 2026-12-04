#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""[EN] Corrected sweep: real orientation field, both metrics, band diagnostics.
[中] 修正版扫描：真实方向场、双指标、带诊断。"""
import sys
sys.path.insert(0, "/root/oldphoto")
import cv2
import numpy as np
from pipeline.step4_repair import ridge_mask, local_rebuild
from indiv.crease_ridge import orient_field
import indiv.med_adaptive as ma

IDS = ["c_024", "c_030", "c_036", "c_046", "c_050", "c_086", "c_091", "c_095"]
ROOT = "/root/oldphoto/out/show2"


def dog_e(g):
    f = g.astype(np.float32)
    d = f - cv2.GaussianBlur(f, (0, 0), 1.2)
    return d * d


def ngrad(g, th):
    f = g.astype(np.float32)
    gx = cv2.Sobel(f, cv2.CV_32F, 1, 0, 3)
    gy = cv2.Sobel(f, cv2.CV_32F, 0, 1, 3)
    return np.abs(gx * np.cos(th) + gy * np.sin(th))


def load(i):
    d = f"{ROOT}/{i}"
    pre = cv2.imread(f"{d}/01_pre.png")
    mm = cv2.imread(f"{d}/02a_mask_model.png", cv2.IMREAD_GRAYSCALE)
    hard = cv2.imread(f"{d}/02_mask_hard.png", cv2.IMREAD_GRAYSCALE)
    ridge = cv2.bitwise_and(ridge_mask(mm), hard)
    th = orient_field(cv2.GaussianBlur(ridge.astype(np.float32) / 255.0, (0, 0), 3.0))
    ths = cv2.GaussianBlur(th, (0, 0), 9.0)
    return pre, ridge, ths


VAR = [
    ("A group", lambda p, r: local_rebuild(p, r)),
    ("k41", lambda p, r: ma.local_rebuild_adaptive(p, r, d_lo=0.0, d_hi=0.001, tail=False, wide_ks=(41, 41))),
    ("k31", lambda p, r: ma.local_rebuild_adaptive(p, r, d_lo=0.0, d_hi=0.001, tail=False, wide_ks=(31, 31))),
    ("adap25-41", lambda p, r: ma.local_rebuild_adaptive(p, r, tail=False)),
    ("adap25-31", lambda p, r: ma.local_rebuild_adaptive(p, r, tail=False, wide_ks=(25, 31))),
    ("adap+tail", lambda p, r: ma.local_rebuild_adaptive(p, r, tail=True)),
    ("iter2", lambda p, r: local_rebuild(local_rebuild(p, r), r)),
]

print(f"{'variant':12s} " + " ".join(f"{i[-3:]:>11s}" for i in IDS))
rows = {}
for name, fn in VAR:
    out_r, out_n, out_o, band = [], [], [], []
    for i in IDS:
        pre, ridge, th = load(i)
        m = ridge > 0
        band.append(int(m.sum()))
        if not m.any():
            out_r.append(np.nan); out_n.append(np.nan); out_o.append(0); continue
        o = fn(pre, ridge)
        g0 = cv2.cvtColor(pre, cv2.COLOR_BGR2GRAY)
        g1 = cv2.cvtColor(o, cv2.COLOR_BGR2GRAY)
        out_r.append((1 - dog_e(g1)[m].mean() / dog_e(g0)[m].mean()) * 100)
        out_n.append((1 - ngrad(g1, th)[m].mean() / ngrad(g0, th)[m].mean()) * 100)
        out_o.append(int((np.abs(o.astype(np.int16) - pre.astype(np.int16)).max(axis=2)[~m] > 0).sum()))
    rows[name] = (out_r, out_n, out_o)
    print(f"{name:12s} " + " ".join(f"{('-' if np.isnan(a) else f'{a:5.1f}')}/{('-' if np.isnan(b) else f'{b:5.1f}')}"
                                    for a, b in zip(out_r, out_n)))
    print(f"{'  meanE':12s} {np.nanmean(out_r):5.2f}   meanN {np.nanmean(out_n):5.2f}   outside {sum(out_o)}")

print("\nband_px:", dict(zip(IDS, band)))