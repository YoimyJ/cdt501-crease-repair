#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""[EN] Team vs individual: 4-panel per image + contact sheet + paired statistics.
[中] 团队对个人：逐图四联 + 联系表 + 配对统计检验。"""
import os, sys, json
sys.path.insert(0, "/root/oldphoto")
import cv2
import numpy as np
from scipy import stats
from pipeline.step4_repair import ridge_mask

IDS = ["c_030", "c_036", "c_046", "c_050", "c_086", "c_091", "c_095"]
A = "/root/oldphoto/out/show2"
B = "/root/oldphoto/indiv/out/IW"
OUT = "/root/oldphoto/indiv/figures/final"
os.makedirs(OUT, exist_ok=True)

rows = []
thumbs = []
for i in IDS:
    fa = cv2.imread(f"{A}/{i}/07_final.png")
    fb = cv2.imread(f"{B}/{i}/07_final.png")
    ov = cv2.imread(f"{A}/{i}/04_overlay.png")
    mm = cv2.imread(f"{A}/{i}/02a_mask_model.png", cv2.IMREAD_GRAYSCALE)
    hard = cv2.imread(f"{A}/{i}/02_mask_hard.png", cv2.IMREAD_GRAYSCALE)
    ridge = cv2.bitwise_and(ridge_mask(mm), hard)
    ys, xs = np.where(ridge > 0)
    y0, y1 = max(0, ys.min() - 40), min(fa.shape[0], ys.max() + 40)
    x0, x1 = max(0, xs.min() - 40), min(fa.shape[1], xs.max() + 40)
    ca, cb = fa[y0:y1, x0:x1], fb[y0:y1, x0:x1]
    # [EN] same 2x zoom for both so the comparison is fair
    ca = cv2.resize(ca, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    cb = cv2.resize(cb, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    hh = 560
    def fit(img):
        s = hh / img.shape[0]
        return cv2.resize(img, (int(img.shape[1] * s), hh), interpolation=cv2.INTER_AREA)
    p1, p2, p3, p4 = fit(fa), fit(ov if ov is not None else fa), fit(ca), fit(cb)
    gap = np.full((hh, 8, 3), 255, np.uint8)
    panel = np.hstack([p1, gap, p2, gap, p3, gap, p4])
    labels = ["input", "declared band", "group (A)", "individual (IW-WK)"]
    xx, acc = 0, []
    for img, lb in zip([p1, p2, p3, p4], labels):
        cv2.putText(panel, lb, (xx + 8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(panel, lb, (xx + 8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1, cv2.LINE_AA)
        xx += img.shape[1] + 8
    cv2.putText(panel, i, (panel.shape[1] - 120, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(panel, i, (panel.shape[1] - 120, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.imwrite(f"{OUT}/{i}_4panel.jpg", panel, [cv2.IMWRITE_JPEG_QUALITY, 94])
    s = 1500 / panel.shape[1]
    thumbs.append(cv2.resize(panel, None, fx=s, fy=s, interpolation=cv2.INTER_AREA))

# [EN] contact sheet: all seven, one row each
cv2.imwrite(f"{OUT}/summary_7.jpg", np.vstack(thumbs), [cv2.IMWRITE_JPEG_QUALITY, 92])

# ---------- paired statistics from the end-to-end run ----------
def dog_e(g):
    f = g.astype(np.float32)
    d = f - cv2.GaussianBlur(f, (0, 0), 1.2)
    return d * d

from indiv.crease_ridge import orient_field
def ngrad(g, th):
    f = g.astype(np.float32)
    gx = cv2.Sobel(f, cv2.CV_32F, 1, 0, 3)
    gy = cv2.Sobel(f, cv2.CV_32F, 0, 1, 3)
    return np.abs(gx * np.cos(th) + gy * np.sin(th))

E, N, dE, dN = [], [], [], []
for i in IDS:
    pre = cv2.imread(f"{A}/{i}/01_pre.png")
    sa = cv2.imread(f"{A}/{i}/05_struct.png")
    sb = cv2.imread(f"{B}/{i}/05_struct.png")
    mm = cv2.imread(f"{A}/{i}/02a_mask_model.png", cv2.IMREAD_GRAYSCALE)
    hard = cv2.imread(f"{A}/{i}/02_mask_hard.png", cv2.IMREAD_GRAYSCALE)
    ridge = cv2.bitwise_and(ridge_mask(mm), hard)
    m = ridge > 0
    th = cv2.GaussianBlur(orient_field(cv2.GaussianBlur(ridge.astype(np.float32) / 255.0, (0, 0), 3.0)), (0, 0), 9.0)
    g0 = cv2.cvtColor(pre, cv2.COLOR_BGR2GRAY)
    ga, gb = cv2.cvtColor(sa, cv2.COLOR_BGR2GRAY), cv2.cvtColor(sb, cv2.COLOR_BGR2GRAY)
    a = (1 - dog_e(gb)[m].mean() / dog_e(g0)[m].mean()) * 100
    b = (1 - dog_e(ga)[m].mean() / dog_e(g0)[m].mean()) * 100
    na = (1 - ngrad(ga, th)[m].mean() / ngrad(g0, th)[m].mean()) * 100
    nb = (1 - ngrad(gb, th)[m].mean() / ngrad(g0, th)[m].mean()) * 100
    E.append((b, a)); N.append((na, nb)); dE.append(a - b); dN.append(nb - na)

E = np.array(E); N = np.array(N)
print(f"{'id':7s} {'E_A':>6s} {'E_IW':>6s} {'gain':>6s} | {'N_A':>6s} {'N_IW':>6s} {'gain':>6s}")
for i, e, n, de_, dn in zip(IDS, E, N, dE, dN):
    print(f"{i:7s} {e[0]:6.2f} {e[1]:6.2f} {de_:+6.2f} | {n[0]:6.2f} {n[1]:6.2f} {dn:+6.2f}")

def report(name, x):
    w = stats.wilcoxon(x, alternative="greater")
    t = stats.ttest_rel(x + 0, np.zeros_like(x))
    d = x.mean() / x.std(ddof=1)
    print(f"\n[{name}] n={len(x)} mean gain={x.mean():+.2f} median={np.median(x):+.2f} "
          f"min={x.min():+.2f} max={x.max():+.2f} wins={int((x>0).sum())}/{len(x)}")
    print(f"  Wilcoxon signed-rank one-sided: W={w.statistic:.1f} p={w.pvalue:.4f}")
    print(f"  paired t (vs 0): t={t.statistic:.2f} p={t.pvalue:.4f}  Cohen's d={d:.2f}")

report("R_E gain (pt)", np.array(dE))
report("R_N gain (pt)", np.array(dN))
print("\nfiles:", OUT)