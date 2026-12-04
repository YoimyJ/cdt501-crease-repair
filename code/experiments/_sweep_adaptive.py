#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""[EN] Sweep adaptive-median variants on the 8 crease images.
[中] 在 8 张折痕图上扫描自适应中值的各个变体。"""
import sys
sys.path.insert(0, "/root/oldphoto")
import cv2
import numpy as np
from pipeline.step4_repair import ridge_mask, local_rebuild
import indiv.med_adaptive as ma

IDS = ["c_024", "c_030", "c_036", "c_046", "c_050", "c_086", "c_091", "c_095"]
ROOT = "/root/oldphoto/out/show2"


def dog_energy(gray):
    """[EN] E = mean(DoG(I, sigma=1.2)^2) — the metric fixed in the plan's section 3.
    [中] E = mean(DoG(I, σ=1.2)²)，即方案第 3 节定死的指标。"""
    f = gray.astype(np.float32)
    d = f - cv2.GaussianBlur(f, (0, 0), 1.2)
    return d * d


def normal_grad(gray, theta):
    f = gray.astype(np.float32)
    gx = cv2.Sobel(f, cv2.CV_32F, 1, 0, 3)
    gy = cv2.Sobel(f, cv2.CV_32F, 0, 1, 3)
    return np.abs(gx * np.cos(theta) + gy * np.sin(theta))


def load(i):
    d = f"{ROOT}/{i}"
    pre = cv2.imread(f"{d}/01_pre.png")
    mm = cv2.imread(f"{d}/02a_mask_model.png", cv2.IMREAD_GRAYSCALE)
    hard = cv2.imread(f"{d}/02_mask_hard.png", cv2.IMREAD_GRAYSCALE)
    ridge = cv2.bitwise_and(ridge_mask(mm), hard)
    return pre, ridge


def evaluate(pre, out, ridge, theta, m):
    g0 = cv2.cvtColor(pre, cv2.COLOR_BGR2GRAY)
    g1 = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
    e0, e1 = dog_energy(g0), dog_energy(g1)
    r = 1.0 - e1[m].mean() / max(1e-9, e0[m].mean())
    ng0, ng1 = normal_grad(g0, theta), normal_grad(g1, theta)
    rn = 1.0 - ng1[m].mean() / max(1e-9, ng0[m].mean())
    outside = int((np.abs(out.astype(np.int16) - pre.astype(np.int16)).max(axis=2)[~m] > 0).sum())
    return r * 100, rn * 100, outside


def main():
    variants = [
        ("A  group 5/9/15", lambda p, r: local_rebuild(p, r)),
        ("k41 only        ", lambda p, r: ma.local_rebuild_adaptive(
            p, r, d_lo=0.0, d_hi=0.001, tail=False, wide_ks=(41, 41))),
        ("adap no-tail    ", lambda p, r: ma.local_rebuild_adaptive(p, r, tail=False)),
        ("adap +tail      ", lambda p, r: ma.local_rebuild_adaptive(p, r, tail=True)),
        ("adap 2.0-4.5    ", lambda p, r: ma.local_rebuild_adaptive(p, r, d_lo=2.0, d_hi=4.5, tail=False)),
        ("adap 3.0-6.0    ", lambda p, r: ma.local_rebuild_adaptive(p, r, d_lo=3.0, d_hi=6.0, tail=False)),
        ("fixed 25        ", lambda p, r: ma.local_rebuild_adaptive(
            p, r, d_lo=0.0, d_hi=0.001, tail=False, wide_ks=(25, 25))),
    ]

    print(f"{'variant':18s} " + " ".join(f"{i:>13s}" for i in IDS) + "   meanR")
    results = {}
    for name, fn in variants:
        row = []
        for i in IDS:
            pre, ridge = load(i)
            m = ridge > 0
            th = np.zeros(pre.shape[:2], np.float32)
            out = fn(pre, ridge)
            r, rn, oc = evaluate(pre, out, ridge, th, m)
            row.append((r, rn, oc))
        results[name] = row
        print(f"{name:18s} " + " ".join(f"{v[0]:6.1f}/{v[1]:5.1f}" for v in row)
              + f"   {np.mean([v[0] for v in row]):5.2f}")

    # [EN] every variant must leave zero changed pixels outside the band
    # [中] 每个变体在 band 之外都必须零改动
    print("\noutside_changed_px (must be 0):")
    for name, row in results.items():
        print(f"  {name:18s} {[v[2] for v in row]}")


if __name__ == "__main__":
    main()