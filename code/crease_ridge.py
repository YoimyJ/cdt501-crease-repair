#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""indiv/crease_ridge.py — ridge detection for crease bands
[EN] Frangi multi-scale ridge response -> binary band -> orientation field.
[中] Frangi 多尺度脊线响应 -> 二值 band -> 方向场。
[EN] This module is self-contained: numpy + OpenCV + scikit-image only.
[中] 本模块自包含：只依赖 numpy、OpenCV、scikit-image。
"""
import numpy as np
import cv2
from skimage.filters import frangi


def frangi_response(gray, sigmas=(1.5, 3.0, 5.0), black_ridges=False):
    """[EN] Normalised bright-ridge response. / [中] 归一化的亮脊响应。
    [EN] black_ridges=False because creases usually carry a specular highlight.
    [中] black_ridges=False：折痕通常带高光，属于亮脊而非暗脊。
    """
    f = gray.astype(np.float32) / 255.0
    resp = frangi(f, sigmas=sigmas, black_ridges=black_ridges)
    lo, hi = float(resp.min()), float(resp.max())
    resp = (resp - lo) / (hi - lo + 1e-8)
    return resp.astype(np.float32)


def band_from_response(resp, q=95, min_ar=6.0, min_span=0.3, close_k=7, min_area=30):
    """[EN] Threshold + close + connected-component acceptance -> 0/255 band.
    [中] 阈值 + 闭运算 + 连通域筛选 -> 0/255 的 band。
    [EN] A crease must be elongated (aspect ratio) and long (span over the frame).
    [中] 折痕必须是细长的（长宽比）且够长（占画幅比例）。
    """
    h, w = resp.shape
    thr = float(np.percentile(resp, q))
    mask = (resp > thr).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((close_k, close_k), np.uint8))

    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask, 8, cv2.CV_32S)
    out = np.zeros_like(mask)
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        if area < min_area:
            continue
        ar = max(bw, bh) / max(1, min(bw, bh))
        span = max(bw, bh) / max(h, w)
        if ar >= min_ar and span >= min_span:
            out[lab == i] = 255
    return out


def orient_field(resp, ksize=15):
    """[EN] Structure tensor -> dominant orientation (radians, normal direction).
    [中] 结构张量 -> 主方向（弧度，法向）。
    [EN] The tangential direction used by the filler is theta + pi/2.
    [中] 填充用的切向为 theta + pi/2。
    """
    k = ksize if ksize % 2 == 1 else ksize + 1
    gx = cv2.Sobel(resp, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(resp, cv2.CV_32F, 0, 1, ksize=3)
    jxx = cv2.GaussianBlur(gx * gx, (k, k), 0)
    jyy = cv2.GaussianBlur(gy * gy, (k, k), 0)
    jxy = cv2.GaussianBlur(gx * gy, (k, k), 0)
    theta = 0.5 * np.arctan2(2.0 * jxy, jxx - jyy + 1e-8)
    return theta.astype(np.float32)


def detect(gray, sigmas=(1.5, 3.0, 5.0), q=95, min_ar=6.0, min_span=0.3):
    """[EN] Convenience: response + band + theta in one call. / [中] 一次调用返回响应、band 与方向。"""
    resp = frangi_response(gray, sigmas=sigmas)
    band = band_from_response(resp, q=q, min_ar=min_ar, min_span=min_span)
    theta = orient_field(resp)
    return resp, band, theta


if __name__ == "__main__":
    import argparse, os
    ap = argparse.ArgumentParser()
    ap.add_argument("--img", required=True)
    ap.add_argument("--out", default="")
    ap.add_argument("--q", type=float, default=95)
    ap.add_argument("--min-ar", type=float, default=6.0)
    ap.add_argument("--min-span", type=float, default=0.3)
    a = ap.parse_args()

    img = cv2.imread(a.img, cv2.IMREAD_COLOR)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    resp, band, theta = detect(gray, q=a.q, min_ar=a.min_ar, min_span=a.min_span)
    area = float((band > 0).mean()) * 100
    print("band_area_pct %.3f" % area)

    if a.out:
        ov = img.copy()
        ov[band > 0] = (0.45 * ov[band > 0] + 0.55 * np.array([0, 0, 255])).astype(np.uint8)
        cv2.imwrite(a.out, ov)
        print("overlay", a.out)
