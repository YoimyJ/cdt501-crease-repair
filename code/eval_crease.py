#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""indiv/eval_crease.py — crease metrics
[EN] R_band (residual ratio), PSNR_band / SSIM_band when a clean reference exists,
     FP_rate on clean images, and wall-clock timing.
[中] 折痕残留比 R_band、有干净参照时的 PSNR_band / SSIM_band、干净图误检率 FP_rate、耗时。
"""
import argparse, json, os, time
import numpy as np
import cv2


def dog_energy(gray, band, sigma=1.2):
    """[EN] Mean squared high-pass energy inside the band.
    [中] band 内高通能量的均方值。
    [EN] DoG = Gaussian(sigma) - Gaussian(1.6*sigma), a cheap band-pass.
    [中] DoG = 高斯(sigma) 减 高斯(1.6*sigma)，低成本带通。
    """
    f = gray.astype(np.float32)
    g1 = cv2.GaussianBlur(f, (0, 0), sigma)
    hp = f - g1  # [EN] high-pass residual / [中] 高通残差
    m = band > 0
    if not m.any():
        return 0.0
    return float(np.mean(hp[m] ** 2))


def psnr(a, b, band=None):
    d = (a.astype(np.float32) - b.astype(np.float32)) ** 2
    if band is not None:
        d = d[band > 0]
    mse = float(np.mean(d))
    if mse <= 1e-9:
        return 99.0
    return float(10.0 * np.log10(255.0 ** 2 / mse))


def ssim_band(a, b, band):
    """[EN] SSIM restricted to the band (local 11x11, sigma 1.5).
    [中] 只在 band 内计算 SSIM（11×11 窗口，σ=1.5）。
    """
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    x = a.astype(np.float32); y = b.astype(np.float32)
    mx = cv2.GaussianBlur(x, (11, 11), 1.5); my = cv2.GaussianBlur(y, (11, 11), 1.5)
    sxx = cv2.GaussianBlur(x * x, (11, 11), 1.5) - mx * mx
    syy = cv2.GaussianBlur(y * y, (11, 11), 1.5) - my * my
    sxy = cv2.GaussianBlur(x * y, (11, 11), 1.5) - mx * my
    num = (2 * mx * my + c1) * (2 * sxy + c2)
    den = (mx ** 2 + my ** 2 + c1) * (sxx + syy + c2)
    smap = num / (den + 1e-8)
    m = band > 0
    return float(smap[m].mean()) if m.any() else 0.0


def measure(before_path, after_path, band_path, band_from=None):
    """[EN] One image: R_band, PSNR/SSIM on the same fixed band.
    [中] 单图：在同一固定 band 上算 R_band、PSNR/SSIM。
    [EN] The band is computed once and reused for A/B/C — no band switching.
    [中] band 只算一次，A/B/C 共用，避免换掩码换分数。
    """
    b4 = cv2.imread(before_path, cv2.IMREAD_COLOR)
    af = cv2.imread(after_path, cv2.IMREAD_COLOR)
    if b4 is None or af is None:
        raise SystemExit("missing image: %s / %s" % (before_path, after_path))
    if af.shape != b4.shape:
        af = cv2.resize(af, (b4.shape[1], b4.shape[0]), interpolation=cv2.INTER_LANCZOS4)

    if band_path and os.path.isfile(band_path):
        band = cv2.imread(band_path, cv2.IMREAD_GRAYSCALE)
    elif band_from is not None:
        band = band_from
    else:
        raise SystemExit("no band")

    gb = cv2.cvtColor(b4, cv2.COLOR_BGR2GRAY)
    ga = cv2.cvtColor(af, cv2.COLOR_BGR2GRAY)
    e_b = dog_energy(gb, band)
    e_a = dog_energy(ga, band)
    r = 1.0 - (e_a / e_b) if e_b > 1e-9 else 0.0

    d = np.abs(af.astype(np.int16) - b4.astype(np.int16)).max(axis=2)
    outside = int((d[band == 0] > 0).sum())

    return dict(
        band_px=int((band > 0).sum()),
        band_pct=float((band > 0).mean() * 100),
        E_before=e_b, E_after=e_a,
        R_band=float(r * 100),
        PSNR_band=psnr(gb, ga, band),
        SSIM_band=ssim_band(gb, ga, band),
        outside_px=outside,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--before", required=True)
    ap.add_argument("--after", required=True)
    ap.add_argument("--band", required=True)
    ap.add_argument("--json", default="")
    a = ap.parse_args()
    t0 = time.time()
    m = measure(a.before, a.after, a.band)
    m["sec"] = round(time.time() - t0, 2)
    print(json.dumps(m, ensure_ascii=False))
    if a.json:
        json.dump(m, open(a.json, "w"), ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
