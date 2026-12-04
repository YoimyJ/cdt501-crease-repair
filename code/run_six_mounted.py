#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""六步流水线总入口:
  python run_six.py --in <原始图目录> --out <产物根目录>
①预处理+几何账本 ②掩码 ③门控 ④结构修复 ⑤光度层 ⑥审计
任一张审计不过 -> exit 3(与设计文档一致)
"""
import argparse, os, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable


def run(mod, args):
    t0 = time.time()
    r = subprocess.run([PY, os.path.join(HERE, mod)] + args, text=True,
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    print(f"[{mod}] {time.time() - t0:.1f}s  -> {r.returncode}")
    tail = r.stdout.strip().splitlines()[-1] if r.stdout.strip() else ""
    if tail:
        print("   " + tail)
    return r.returncode


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="indir", required=True)
    ap.add_argument("--out", dest="outdir", required=True)
    ap.add_argument("--max-side", type=int, default=1024)
    ap.add_argument("--face", action="store_true", help="启用 GFPGAN 人脸分支(步骤④b)")
    ap.add_argument("--crease", default="", help="passthrough: tophat|frangi")
    ap.add_argument("--op", default="", help="passthrough: median|directional")
    a = ap.parse_args()

    t_all = time.time()
    run("prep_mask.py", ["--in", a.indir, "--out", a.outdir, "--max-side", str(a.max_side)])
    run("step2_mask.py", ["--root", a.outdir])
    run("step3_gate.py", ["--root", a.outdir])
    s4 = ["--root", a.outdir]
    if a.crease:
        s4 += ["--crease", a.crease]
    if a.op:
        s4 += ["--op", a.op]
    run("step4_repair.py", s4)
    if a.face:
        run("step4b_face.py", ["--root", a.outdir])
    run("step5_photometric.py", ["--root", a.outdir])
    rc = run("step6_audit.py", ["--root", a.outdir])
    print(f"TOTAL {time.time() - t_all:.1f}s, audit exit={rc}")
    sys.exit(rc)


if __name__ == "__main__":
    main()
