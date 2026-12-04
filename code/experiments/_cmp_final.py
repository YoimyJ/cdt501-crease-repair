#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""[EN] End-to-end compare A(show2 baseline) vs IW(iterwide), on final outputs.
[中] 端到端对比：A（团队基线）对 IW（迭代+宽度门控），用最终输出算。"""
import os, json, csv
import cv2
import numpy as np
from pipeline.step4_repair import ridge_mask
from indiv.crease_ridge import orient_field

IDS = ["c_030", "c_036", "c_046", "c_050", "c_086", "c_091", "c_095"]
A = "/root/oldphoto/out/show2"
B = "/root/oldphoto/indiv/out/IW"


def dog_e(g):
    f = g.astype(np.float32)
    d = f - cv2.GaussianBlur(f, (0, 0), 1.2)
    return d * d


def ngrad(g, th):
    f = g.astype(np.float32)
    gx = cv2.Sobel(f, cv2.CV_32F, 1, 0, 3)
    gy = cv2.Sobel(f, cv2.CV_32F, 0, 1, 3)
    return np.abs(gx * np.cos(th) + gy * np.sin(th))


def find(d, *names):
    for n in names:
        p = os.path.join(d, n)
        if os.path.isfile(p):
            return p
    lst = sorted(f for f in os.listdir(d) if f.endswith(".png"))
    return os.path.join(d, lst[-1]) if lst else None


print(f"{'id':7s} {'R_E(A)':>7s} {'R_E(IW)':>7s} {'R_N(A)':>7s} {'R_N(IW)':>7s} {'out(A)':>7s} {'out(IW)':>7s} {'ms_A':>6s} {'ms_IW':>6s}")
agg = {"aE": [], "bE": [], "aN": [], "bN": []}
for i in IDS:
    da, db = f"{A}/{i}", f"{B}/{i}"
    if not os.path.isdir(db):
        print(i, "missing"); continue
    oa = cv2.imread(find(da, "00_orig.png"))
    ob = cv2.imread(find(db, "00_orig.png"))
    fa = cv2.imread(find(da, "07_final.png"))
    fb = cv2.imread(find(db, "07_final.png"))
    mm = cv2.imread(find(da, "02a_mask_model.png"), cv2.IMREAD_GRAYSCALE)
    hard = cv2.imread(find(da, "02_mask_hard.png"), cv2.IMREAD_GRAYSCALE)
    ridge = cv2.bitwise_and(ridge_mask(mm), hard)
    m = ridge > 0
    th = cv2.GaussianBlur(orient_field(cv2.GaussianBlur(ridge.astype(np.float32) / 255.0, (0, 0), 3.0)), (0, 0), 9.0)
    ga, gb = cv2.cvtColor(oa, cv2.COLOR_BGR2GRAY), cv2.cvtColor(ob, cv2.COLOR_BGR2GRAY)
    xa, xb = cv2.cvtColor(fa, cv2.COLOR_BGR2GRAY), cv2.cvtColor(fb, cv2.COLOR_BGR2GRAY)
    aE = (1 - dog_e(xa)[m].mean() / dog_e(ga)[m].mean()) * 100
    bE = (1 - dog_e(xb)[m].mean() / dog_e(gb)[m].mean()) * 100
    aN = (1 - ngrad(xa, th)[m].mean() / ngrad(ga, th)[m].mean()) * 100
    bN = (1 - ngrad(xb, th)[m].mean() / ngrad(gb, th)[m].mean()) * 100
    oa_px = int((np.abs(fa.astype(np.int16) - oa.astype(np.int16)).max(axis=2)[~m] > 0).sum())
    ob_px = int((np.abs(fb.astype(np.int16) - ob.astype(np.int16)).max(axis=2)[~m] > 0).sum())

    def ms(d):
        p = os.path.join(d, "report.json")
        try:
            return round(json.load(open(p)).get("seconds", 0), 1)
        except Exception:
            return 0
    agg["aE"].append(aE); agg["bE"].append(bE); agg["aN"].append(aN); agg["bN"].append(bN)
    print(f"{i:7s} {aE:7.2f} {bE:7.2f} {aN:7.2f} {bN:7.2f} {oa_px:7d} {ob_px:7d} {ms(da):6.1f} {ms(db):6.1f}")

print(f"{'mean':7s} {np.mean(agg['aE']):7.2f} {np.mean(agg['bE']):7.2f} {np.mean(agg['aN']):7.2f} {np.mean(agg['bN']):7.2f}")

# [EN] audit numbers from report.json / audit csv
for tag, root in (("A", A), ("IW", B)):
    print(f"\n--- {tag} audit ---")
    for i in IDS:
        p = f"{root}/{i}/report.json"
        if not os.path.isfile(p):
            print(i, "no report"); continue
        r = json.load(open(p))
        keys = {k: v for k, v in r.items() if any(t in k.lower() for t in ("outside", "de00", "inside", "ratio", "sec", "pass"))}
        print(i, json.dumps(keys, ensure_ascii=False)[:300])