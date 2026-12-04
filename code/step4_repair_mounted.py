#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""步骤④:结构修复,按 gate.json 档位分两条链路
repair  -> 模型提质 + 掩码外线性校正 + 裁进硬掩码
rebuild -> 模型提质,但**避让人脸框**;再叠加细脊局部重建(细线覆盖全图,含人脸)
合成后:掩码外逐比特等于原图;实际改动区写入 05a_mask_struct.png 供步骤⑥审计
"""
import argparse, json, os, shutil, subprocess, sys
import cv2
import numpy as np

# [EN] Optional individual module mount (stage 4 only). Absent -> group behaviour.
# [中] 可选个人模块挂载（仅步骤④）；缺失时退回团队行为。
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
try:
    from indiv.crease_ridge import detect, orient_field
    from indiv.directional_fill import directional_fill
    _INDIV = True
except ImportError:
    _INDIV = False

REPO = "/root/oldphoto/repo/Bringing-Old-Photos-Back-to-Life"
PY = "/root/oldphoto/venv/bin/python"
FACE_MARGIN = 0.25


def call(cmd, cwd):
    r = subprocess.run(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if r.returncode != 0:
        print(r.stdout[-2000:]); sys.exit("restore failed: " + " ".join(cmd[:3]))


def prep_dirs(ids, pres, base):
    ind, out = os.path.join(base, "in"), os.path.join(base, "out")
    for d in (ind, out):
        if os.path.isdir(d):
            shutil.rmtree(d)
        os.makedirs(d, exist_ok=True)
    for pid, p in zip(ids, pres):
        shutil.copy(p, os.path.join(ind, pid + ".png"))
    return ind, out


def run_quality(ids, pres, base):
    ind, out = prep_dirs(ids, pres, base)
    call([PY, "test.py", "--test_mode", "Full", "--Quality_restore", "--test_input", ind,
          "--outputs_dir", out, "--gpu_ids", "0"], os.path.join(REPO, "Global"))
    return os.path.join(out, "restored_image")


_FD = None


def face_boxes(img):
    """RetinaFace 检测(GPU),返回扩展后的框;失败返回空"""
    global _FD
    if _FD is None:
        try:
            from facexlib.detection import init_detection_model
            _FD = init_detection_model("retinaface_resnet50", half=False, device="cuda")
        except Exception:
            _FD = False
    if not _FD:
        return []
    try:
        import torch
        rgb = img[:, :, ::-1].copy()
        with torch.no_grad():
            boxes, probs = _FD.detect_faces(rgb, 0.5)
        out = []
        h, w = img.shape[:2]
        boxes = np.array(boxes, dtype=np.float32).reshape(-1, np.array(boxes).shape[-1])
        probs = np.array(probs, dtype=np.float32).ravel()
        for k in range(boxes.shape[0]):
            p = probs[k] if k < probs.size else 0.0
            b = boxes[k]
            if p < 0.5:
                continue
            x1, y1, x2, y2 = b[:4]
            dx, dy = (x2 - x1) * FACE_MARGIN, (y2 - y1) * FACE_MARGIN
            out.append((max(0, int(x1 - dx)), max(0, int(y1 - dy)),
                        min(w, int(x2 + dx)), min(h, int(y2 + dy))))
        return out
    except Exception:
        return []


def mask_from_boxes(shape, boxes):
    m = np.zeros(shape[:2], np.uint8)
    for x1, y1, x2, y2 in boxes:
        m[y1:y2, x1:x2] = 255
    return m


def ridge_mask(model_mask, open_k=13, dilate_k=5):
    op = cv2.morphologyEx(model_mask, cv2.MORPH_OPEN, np.ones((open_k, open_k), np.uint8))
    return cv2.dilate(cv2.subtract(model_mask, op), np.ones((dilate_k, dilate_k), np.uint8))


def local_rebuild(pre, ridge, med_ks=(5, 9, 15), inpaints=((2, (9, 9)), (3, (5, 5)))):
    w = (ridge > 0)[:, :, None].repeat(3, axis=2).astype(np.float32)
    b = pre.astype(np.float32)
    for k in med_ks:
        b = b * (1 - w) + cv2.medianBlur(b.astype(np.uint8), k).astype(np.float32) * w
    for r, k in inpaints:
        m = cv2.erode(ridge, np.ones(k, np.uint8))
        b = b * (1 - w) + cv2.inpaint(b.astype(np.uint8), m, r, cv2.INPAINT_NS).astype(np.float32) * w
    return np.clip(np.rint(b), 0, 255).astype(np.uint8)


def fit_linear(orig, rest, keep, sample=400000):
    idx = np.where(keep.reshape(-1))[0]
    if idx.size > sample:
        idx = np.random.choice(idx, sample, replace=False)
    ab = []
    for c in range(3):
        x = rest.reshape(-1, 3)[idx, c].astype(np.float32)
        y = orig.reshape(-1, 3)[idx, c].astype(np.float32)
        if x.std() < 1e-6:
            ab.append((1.0, 0.0)); continue
        a = float(np.cov(x, y)[0, 1] / (x.var() + 1e-6))
        ab.append((a, float(y.mean() - a * x.mean())))
    return ab


def apply_linear(img, ab):
    f = img.astype(np.float32)
    for c, (g, b) in enumerate(ab):
        f[:, :, c] = f[:, :, c] * g + b
    return np.clip(f, 0, 255).astype(np.uint8)


def blend(orig, cand, region, soft):
    w3 = np.repeat(((soft.astype(np.float32) / 255.0) * (region > 0))[:, :, None], 3, axis=2)
    out = np.clip(np.rint(orig.astype(np.float32) * (1 - w3) + cand.astype(np.float32) * w3), 0, 255).astype(np.uint8)
    out[region == 0] = orig[region == 0]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--tmp", default="/root/oldphoto/work/_glob_tmp")
    ap.add_argument("--no-face", action="store_true", help="关闭人脸避让(仅调试用)")
    ap.add_argument("--crease", choices=["tophat", "frangi"], default="tophat",
                    help="ridge source: group top-hat or individual Frangi")
    ap.add_argument("--op", choices=["median", "directional"], default="median",
                    help="filler: group multi-scale median or individual directional")
    a = ap.parse_args()

    items = []
    for pid in sorted(os.listdir(a.root)):
        d = os.path.join(a.root, pid)
        if not os.path.isfile(os.path.join(d, "01_pre.png")):
            continue
        gp = os.path.join(d, "gate.json")
        tier = json.load(open(gp)).get("tier", "repair") if os.path.isfile(gp) else "repair"
        items.append(dict(id=pid, dir=d, pre=os.path.join(d, "01_pre.png"),
                          hard=os.path.join(d, "02_mask_hard.png"), model=os.path.join(d, "02a_mask_model.png"),
                          soft=os.path.join(d, "03_mask_soft.png"), tier=tier))

    rp = run_quality([x["id"] for x in items], [x["pre"] for x in items], os.path.join(a.tmp, "all"))

    rows = []
    for x in items:
        pid, d = x["id"], x["dir"]
        orig = cv2.imread(x["pre"], cv2.IMREAD_COLOR)
        hard = cv2.imread(x["hard"], cv2.IMREAD_GRAYSCALE)
        soft = cv2.imread(x["soft"], cv2.IMREAD_GRAYSCALE)
        rimg = cv2.imread(os.path.join(rp, pid + ".png"), cv2.IMREAD_COLOR)
        if rimg is None:
            print("WARN no restored", pid); continue
        if rimg.shape != orig.shape:
            rimg = cv2.resize(rimg, (orig.shape[1], orig.shape[0]), interpolation=cv2.INTER_LANCZOS4)
        ab = fit_linear(orig, rimg, hard == 0)
        corr = apply_linear(rimg, ab)
        extra = dict(color_gain=[round(g, 4) for g, _ in ab], color_bias=[round(b, 2) for _, b in ab])

        if x["tier"] == "repair":
            out = blend(orig, corr, hard, soft)
            struct = hard.copy()
            mode = "quality+composite"
        else:
            fb = [] if a.no_face else face_boxes(orig)
            fam = mask_from_boxes(orig.shape, fb)
            region = cv2.bitwise_and(hard, cv2.bitwise_not(fam))
            if int((region > 0).sum()) > 200:
                out = blend(orig, corr, region, cv2.GaussianBlur(region, (0, 0), 1.2))
            else:
                out = orig.copy()
            if a.crease == "frangi":
                if not _INDIV:
                    sys.exit("--crease frangi requires the indiv/ module")
                gray = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
                _, band, theta = detect(gray)
                ridge = cv2.bitwise_and(band, hard)
            else:
                mm = cv2.imread(x["model"], cv2.IMREAD_GRAYSCALE)
                ridge = cv2.bitwise_and(ridge_mask(mm), hard)
                theta = None
                if _INDIV:
                    g = cv2.GaussianBlur(ridge.astype(np.float32) / 255.0, (0, 0), 3.0)
                    theta = orient_field(g)
            extra.update(crease=a.crease, op=a.op, ridge_px=int((ridge > 0).sum()))
            if a.op == "directional":
                if not _INDIV:
                    sys.exit("--op directional requires the indiv/ module")
                cand = directional_fill(out, ridge, theta)
            else:
                cand = local_rebuild(out, ridge)
            out = blend(out, cand, ridge, cv2.GaussianBlur(ridge, (0, 0), 1.2))
            struct = cv2.bitwise_or(region, ridge)
            mode = "face-avoid-quality+ridge"
            extra.update(faces=len(fb), face_region_px=int((fam > 0).sum()),
                         model_region_px=int((region > 0).sum()))

        cv2.imwrite(os.path.join(d, "05a_mask_struct.png"), struct)
        cv2.imwrite(os.path.join(d, "05_struct.png"), out)

        diff = np.abs(out.astype(np.int16) - orig.astype(np.int16))
        inside = struct > 0
        st = dict(id=pid, tier=x["tier"], mode=mode, **extra,
                  changed_ratio=round(float((diff.max(axis=2) > 0).mean()), 5),
                  mask_px=int((hard > 0).sum()), struct_px=int(inside.sum()),
                  outside_changed_px=int((diff.max(axis=2)[hard == 0] > 0).sum()),
                  absdiff_inside_max=int(diff[inside].max()) if inside.any() else 0,
                  absdiff_outside_max=int(diff[hard == 0].max()) if (hard == 0).any() else 0)
        json.dump(st, open(os.path.join(d, "struct.json"), "w"), ensure_ascii=False, indent=2)
        rows.append(st); print(json.dumps(st, ensure_ascii=False))
    print("TOTAL", len(rows))


if __name__ == "__main__":
    main()
