#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""[EN] 25-image regression: A vs IW on the same pipeline run, step-4 outputs.
[中] 25 张回归：同一次流水线口径下 A 与 IW 的步骤④对比。"""
import os, sys, json
sys.path.insert(0, "/root/oldphoto")
import cv2
import numpy as np
from pipeline.step4_repair import ridge_mask
from indiv.crease_ridge import orient_field

A = "/root/oldphoto/indiv/out/R25/A"
B = "/root/oldphoto/indiv/out/R25/IW"
CAT = {}
import csv
for r in csv.DictReader(open("/root/oldphoto/out/sum25.csv")):
    CAT[r["image_id"]] = r["category"]


def dog_e(g):
    f = g.astype(np.float32)
    d = f - cv2.GaussianBlur(f, (0, 0), 1.2)
    return d * d


def ngrad(g, th):
    f = g.astype(np.float32)
    gx = cv2.Sobel(f, cv2.CV_32F, 1, 0, 3)
    gy = cv2.Sobel(f, cv2.CV_32F, 0, 1, 3)
    return np.abs(gx * np.cos(th) + gy * np.sin(th))


rows = []
for pid in sorted(os.listdir(A)):
    da, db = os.path.join(A, pid), os.path.join(B, pid)
    if not os.path.isdir(db):
        continue
    pre = cv2.imread(os.path.join(da, "01_pre.png"))
    sa = cv2.imread(os.path.join(da, "05_struct.png"))
    sb = cv2.imread(os.path.join(db, "05_struct.png"))
    mm = cv2.imread(os.path.join(da, "02a_mask_model.png"), cv2.IMREAD_GRAYSCALE)
    hard = cv2.imread(os.path.join(da, "02_mask_hard.png"), cv2.IMREAD_GRAYSCALE)
    ridge = cv2.bitwise_and(ridge_mask(mm), hard)
    m = ridge > 0
    band = int(m.sum())
    ra = json.load(open(os.path.join(da, "report.json")))
    rb = json.load(open(os.path.join(db, "report.json")))
    if band:
        th = cv2.GaussianBlur(orient_field(cv2.GaussianBlur(ridge.astype(np.float32) / 255.0, (0, 0), 3.0)), (0, 0), 9.0)
        g0 = cv2.cvtColor(pre, cv2.COLOR_BGR2GRAY)
        ga, gb = cv2.cvtColor(sa, cv2.COLOR_BGR2GRAY), cv2.cvtColor(sb, cv2.COLOR_BGR2GRAY)
        eA = (1 - dog_e(ga)[m].mean() / dog_e(g0)[m].mean()) * 100
        eB = (1 - dog_e(gb)[m].mean() / dog_e(g0)[m].mean()) * 100
        nA = (1 - ngrad(ga, th)[m].mean() / ngrad(g0, th)[m].mean()) * 100
        nB = (1 - ngrad(gb, th)[m].mean() / ngrad(g0, th)[m].mean()) * 100
    else:
        eA = eB = nA = nB = None
    rows.append(dict(cat=CAT.get(pid, "?"), id=pid, band=band, eA=eA, eB=eB, nA=nA, nB=nB,
                     outA=ra.get("outside_changed_px"), outB=rb.get("outside_changed_px"),
                     dA=ra.get("de00_outside_p95"), dB=rb.get("de00_outside_p95"),
                     cA=ra.get("changed_ratio"), cB=rb.get("changed_ratio"),
                     okA=ra.get("pass_outside") and ra.get("pass_struct") and ra.get("pass_de"),
                     okB=rb.get("pass_outside") and rb.get("pass_struct") and rb.get("pass_de")))

print(f"{'cat':13s} {'id':16s} {'band':>6s} {'E_A':>6s} {'E_IW':>6s} {'dE':>6s} {'N_A':>6s} {'N_IW':>6s} {'dN':>6s} {'dE00out':>7s} {'ok':>3s}")
dE, dN = [], []
for r in rows:
    if r["band"]:
        dE.append(r["eB"] - r["eA"]); dN.append(r["nB"] - r["nA"])
        print(f"{r['cat']:13s} {r['id']:16s} {r['band']:6d} {r['eA']:6.1f} {r['eB']:6.1f} {r['eB']-r['eA']:+6.1f} "
              f"{r['nA']:6.1f} {r['nB']:6.1f} {r['nB']-r['nA']:+6.1f} {r['dB']-r['dA']:+7.3f} {str(bool(r['okB']))[:1]:>3s}")
    else:
        print(f"{r['cat']:13s} {r['id']:16s} {0:6d} {'no band':>39s} {r['dB']-r['dA']:+7.3f} {str(bool(r['okB']))[:1]:>3s}")

print(f"\nwith band: n={len(dE)}  mean dE={np.mean(dE):+.2f}  min={np.min(dE):+.2f}  mean dN={np.mean(dN):+.2f}  min={np.min(dN):+.2f}")
neg = [(r['id'], round(r['eB']-r['eA'], 2)) for r in rows if r['band'] and r['eB'] - r['eA'] < -1]
print("regressions (<-1pt):", neg if neg else "none")
print("outside_changed_px A max:", max(r['outA'] or 0 for r in rows), " IW max:", max(r['outB'] or 0 for r in rows))
print("dE00_outside_p95 A max: %.3f  IW max: %.3f" % (max(r['dA'] or 0 for r in rows), max(r['dB'] or 0 for r in rows)))
print("audit pass A: %d/%d   IW: %d/%d" % (sum(bool(r['okA']) for r in rows), len(rows), sum(bool(r['okB']) for r in rows), len(rows)))
print("mean changed_ratio A %.4f -> IW %.4f" % (np.mean([r['cA'] for r in rows]), np.mean([r['cB'] for r in rows])))
json.dump(rows, open("/root/oldphoto/indiv/metrics/reg25.json", "w"), ensure_ascii=False, indent=1)