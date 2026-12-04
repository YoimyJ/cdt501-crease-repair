#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""[EN] A/B evaluation: does directional fill leave less crease residue than median?
[中] A/B 判定：方向性填充相比二维中值，折痕残留是否更少。

[EN] Metric core: a crease is a luminance step ACROSS the ridge, so the
     ridge-normal gradient magnitude is the direct measure of residue.
[中] 指标核心：折痕是跨脊的亮度台阶，因此脊法向梯度幅值是残留的直接度量。
"""
import csv
import json
import os
import sys

sys.path.insert(0, "/root/oldphoto")
import cv2
import numpy as np

from indiv.crease_ridge import orient_field
from pipeline.step4_repair import ridge_mask

IDS = ["c_036", "c_050", "c_091"]
ROOT = "/root/oldphoto/indiv/out"
TEAM = "/root/oldphoto/out/show2"
FIG = "/root/oldphoto/indiv/figures/ab"
MET = "/root/oldphoto/indiv/metrics"


def hp(g, sigma=1.2):
    f = g.astype(np.float32)
    return f - cv2.GaussianBlur(f, (0, 0), sigma)


def band_metrics(gray, ridge, theta):
    m = ridge > 0
    f = gray.astype(np.float32)
    gx = cv2.Sobel(f, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(f, cv2.CV_32F, 0, 1, ksize=3)
    # [EN] gradient projected onto the ridge normal / [中] 梯度投影到脊法向
    gn = np.abs(gx * np.cos(theta) + gy * np.sin(theta))
    h = hp(gray)
    return {
        "band_px": int(m.sum()),
        "normal_grad": float(gn[m].mean()) if m.any() else 0.0,
        "normal_grad_p90": float(np.percentile(gn[m], 90)) if m.any() else 0.0,
        "band_hp_std": float(h[m].std()) if m.any() else 0.0,
        "band_std": float(f[m].std()) if m.any() else 0.0,
        "out_hp_std": float(h[~m].std()) if (~m).any() else 0.0,
    }


def crop_box(ridge, pad=45):
    m = (ridge > 0).astype(np.uint8)
    pts = cv2.findNonZero(m)
    if pts is None:
        h, w = ridge.shape
        return 0, 0, w, h
    x, y, w, h = cv2.boundingRect(pts)
    return (max(0, x - pad), max(0, y - pad),
            min(ridge.shape[1], x + w + pad), min(ridge.shape[0], y + h + pad))


def tag(img, text):
    o = img.copy()
    cv2.rectangle(o, (0, 0), (o.shape[1], 30), (0, 0, 0), -1)
    cv2.putText(o, text, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return o


def main():
    os.makedirs(FIG, exist_ok=True)
    os.makedirs(MET, exist_ok=True)
    rows, detail = [], {}

    for i in IDS:
        pre = cv2.imread(f"{ROOT}/A/{i}/01_pre.png")
        model = cv2.imread(f"{ROOT}/A/{i}/02a_mask_model.png", cv2.IMREAD_GRAYSCALE)
        hard = cv2.imread(f"{ROOT}/A/{i}/02_mask_hard.png", cv2.IMREAD_GRAYSCALE)
        ridge = cv2.bitwise_and(ridge_mask(model), hard)
        # [EN] same orientation field used by the filler / [中] 与填充器同一方向场
        theta = orient_field(cv2.GaussianBlur(ridge.astype(np.float32) / 255.0, (0, 0), 3.0))

        g_pre = cv2.cvtColor(pre, cv2.COLOR_BGR2GRAY)
        g_a = cv2.cvtColor(cv2.imread(f"{ROOT}/A/{i}/05_struct.png"), cv2.COLOR_BGR2GRAY)
        g_b = cv2.cvtColor(cv2.imread(f"{ROOT}/B/{i}/05_struct.png"), cv2.COLOR_BGR2GRAY)

        # [EN] regression: A should reproduce the group run / [中] 回归：A 应复现团队结果
        tp = f"{TEAM}/{i}/05_struct.png"
        reg = None
        if os.path.exists(tp):
            g_t = cv2.cvtColor(cv2.imread(tp), cv2.COLOR_BGR2GRAY)
            if g_t.shape == g_a.shape:
                reg = float(cv2.matchTemplate(g_a.astype(np.float32),
                                              g_t.astype(np.float32),
                                              cv2.TM_CCOEFF_NORMED)[0][0])

        mp, ma, mb = band_metrics(g_pre, ridge, theta), band_metrics(g_a, ridge, theta), band_metrics(g_b, ridge, theta)
        # [EN] residue reduction relative to the unrepaired input / [中] 相对未修复输入的总降幅
        red_a = 1.0 - ma["normal_grad"] / mp["normal_grad"]
        red_b = 1.0 - mb["normal_grad"] / mp["normal_grad"]
        # [EN] extra gain of B over A, the only number that matters for the claim
        # [中] B 相对 A 的额外降幅，这是本方案唯一要看结论的数
        gain = 1.0 - mb["normal_grad"] / ma["normal_grad"]
        # [EN] texture preservation outside the band / [中] 带外纹理保留率
        keep = mb["out_hp_std"] / ma["out_hp_std"]

        rows.append({
            "id": i, "band_px": ma["band_px"],
            "pre_grad": round(mp["normal_grad"], 3),
            "A_grad": round(ma["normal_grad"], 3),
            "B_grad": round(mb["normal_grad"], 3),
            "A_red_pct": round(red_a * 100, 2),
            "B_red_pct": round(red_b * 100, 2),
            "B_over_A_pct": round(gain * 100, 2),
            "A_bandhp": round(ma["band_hp_std"], 3),
            "B_bandhp": round(mb["band_hp_std"], 3),
            "A_bandstd": round(ma["band_std"], 2),
            "B_bandstd": round(mb["band_std"], 2),
            "out_hp_keep": round(keep, 3),
            "reg_vs_team": None if reg is None else round(reg, 4),
        })
        detail[i] = {"pre": mp, "A": ma, "B": mb}

        # [EN] side-by-side 2x crop: input / median / directional
        x0, y0, x1, y1 = crop_box(ridge)
        panels = []
        for img, txt in ((pre, f"{i}  input"), (cv2.imread(f"{ROOT}/A/{i}/05_struct.png"), "A  tophat+median"),
                         (cv2.imread(f"{ROOT}/B/{i}/05_struct.png"), "B  tophat+directional")):
            p = img[y0:y1, x0:x1]
            p = cv2.resize(p, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
            panels.append(tag(p, txt))
        hmin = min(p.shape[0] for p in panels)
        panels = [p[:hmin] for p in panels]
        cv2.imwrite(f"{FIG}/{i}_AB.png", np.hstack(panels))

        # [EN] residue-only heat map: |normal gradient| in the band
        # [中] 残差热图：带内法向梯度绝对值
        for nm, g in (("A", g_a), ("B", g_b)):
            f = g.astype(np.float32)
            gx = cv2.Sobel(f, cv2.CV_32F, 1, 0, ksize=3)
            gy = cv2.Sobel(f, cv2.CV_32F, 0, 1, ksize=3)
            gn = np.abs(gx * np.cos(theta) + gy * np.sin(theta))
            v = np.clip(gn / 40.0, 0, 1) * 255
            hm = cv2.applyColorMap(v.astype(np.uint8) @ np.ones((1, 1), np.float32) if False else v.astype(np.uint8),
                                   cv2.COLORMAP_INFERNO)
            cv2.imwrite(f"{FIG}/{i}_{nm}_resid.png", hm[y0:y1, x0:x1])

    with open(f"{MET}/ab_eval.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    json.dump(detail, open(f"{MET}/ab_eval.json", "w", encoding="utf-8"), indent=1)

    print(f"{'id':8s} {'band':>6s} {'pre':>7s} {'A':>7s} {'B':>7s} {'A_red%':>7s} {'B_red%':>7s} {'B/A%':>7s} {'keep':>6s} {'reg':>7s}")
    for r in rows:
        print(f"{r['id']:8s} {r['band_px']:6d} {r['pre_grad']:7.2f} {r['A_grad']:7.2f} {r['B_grad']:7.2f} "
              f"{r['A_red_pct']:7.2f} {r['B_red_pct']:7.2f} {r['B_over_A_pct']:7.2f} {r['out_hp_keep']:6.3f} "
              f"{(r['reg_vs_team'] if r['reg_vs_team'] is not None else -1):7.3f}")
    mean = sum(r["B_over_A_pct"] for r in rows) / len(rows)
    print(f"MEAN B_over_A = {mean:.2f}%")


if __name__ == "__main__":
    main()
