#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""[EN] Regression check: run IW-WK step-4 on the 25-image group evaluation set and
compare against the group baseline, per image. Masks are reused, so no "new mask,
new score" complaint.
[中] 回归检验：在团队 25 张评测集上跑 IW-WK 步骤④，逐图与团队基线对比。
掩码直接复用，避免"换掩码换分数"。"""
import os, sys, json
sys.path.insert(0, "/root/oldphoto")
import cv2
import numpy as np
from pipeline.step4_repair import ridge_mask, local_rebuild
from indiv.crease_ridge import orient_field
from indiv.med_itergate import local_rebuild_iterwide

BASE = "/root/oldphoto/out/eval"
OUT = "/root/oldphoto/indiv/out/R25"
CATS = ["group", "heavy_damage", "light_scratch", "noface_scene", "text_seal"]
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


rows = []
for cat in CATS:
    cd = os.path.join(BASE, cat)
    if not os.path.isdir(cd):
        continue
    for pid in sorted(os.listdir(cd)):
        d = os.path.join(cd, pid)
        pre_p = os.path.join(d, "01_pre.png")
        if not os.path.isfile(pre_p):
            continue
        pre = cv2.imread(pre_p)
        old = cv2.imread(os.path.join(d, "05_struct.png"))
        mm = cv2.imread(os.path.join(d, "02a_mask_model.png"), cv2.IMREAD_GRAYSCALE)
        hard = cv2.imread(os.path.join(d, "02_mask_hard.png"), cv2.IMREAD_GRAYSCALE)
        if mm is None or hard is None:
            rows.append((cat, pid, 0, None, None, None, None, "no-mask"))
            continue
        ridge = cv2.bitwise_and(ridge_mask(mm), hard)
        m = ridge > 0
        band = int(m.sum())
        new = local_rebuild_iterwide(pre, ridge)
        outs = int((np.abs(new.astype(np.int16) - pre.astype(np.int16)).max(axis=2)[~m] > 0).sum()) if band else 0
        if band:
            th = cv2.GaussianBlur(orient_field(cv2.GaussianBlur(ridge.astype(np.float32) / 255.0, (0, 0), 3.0)), (0, 0), 9.0)
            g0 = cv2.cvtColor(pre, cv2.COLOR_BGR2GRAY)
            gA = cv2.cvtColor(old, cv2.COLOR_BGR2GRAY)
            gB = cv2.cvtColor(new, cv2.COLOR_BGR2GRAY)
            eA = (1 - dog_e(gA)[m].mean() / dog_e(g0)[m].mean()) * 100
            eB = (1 - dog_e(gB)[m].mean() / dog_e(g0)[m].mean()) * 100
            nA = (1 - ngrad(gA, th)[m].mean() / ngrad(g0, th)[m].mean()) * 100
            nB = (1 - ngrad(gB, th)[m].mean() / ngrad(g0, th)[m].mean()) * 100
        else:
            eA = eB = nA = nB = None
        # [EN] changed footprint: how much of the frame each version alters
        chA = float((np.abs(old.astype(np.int16) - pre.astype(np.int16)).max(axis=2) > 0).mean()) * 100
        chB = float((np.abs(new.astype(np.int16) - pre.astype(np.int16)).max(axis=2) > 0).mean()) * 100
        rows.append((cat, pid, band, eA, eB, nA, nB, f"out={outs} chgA={chA:.2f}% chgB={chB:.2f}%"))
        os.makedirs(os.path.join(OUT, pid), exist_ok=True)
        cv2.imwrite(os.path.join(OUT, pid, "05_struct_iw.png"), new)

print(f"{'cat':14s} {'id':16s} {'band':>7s} {'E_A':>6s} {'E_IW':>6s} {'dE':>6s} {'N_A':>6s} {'N_IW':>6s} {'dN':>6s}  note")
dEs, dNs = [], []
for cat, pid, band, eA, eB, nA, nB, note in rows:
    if band:
        dEs.append(eB - eA); dNs.append(nB - nA)
        print(f"{cat:14s} {pid:16s} {band:7d} {eA:6.1f} {eB:6.1f} {eB-eA:+6.1f} {nA:6.1f} {nB:6.1f} {nB-nA:+6.1f}  {note}")
    else:
        print(f"{cat:14s} {pid:16s} {band:7d} {'-':>6s} {'-':>6s} {'-':>6s} {'-':>6s} {'-':>6s} {'-':>6s}  {note}")

print(f"\nn={len(dEs)}  mean dE={np.mean(dEs):+.2f}  min dE={np.min(dEs):+.2f}  worst id={[r[1] for r in rows if r[3] is not None][int(np.argmin(dEs))]}")
print(f"       mean dN={np.mean(dNs):+.2f}  min dN={np.min(dNs):+.2f}")
print("outside_changed_px:", "ALL 0" if all("out=0" in r[7] or r[7] == "no-mask" for r in rows) else "CHECK")
json.dump([{"cat": r[0], "id": r[1], "band_px": r[2], "E_A": r[3], "E_IW": r[4], "N_A": r[5], "N_IW": r[6], "note": r[7]} for r in rows],
          open("/root/oldphoto/indiv/metrics/reg25.json", "w"), ensure_ascii=False, indent=1)