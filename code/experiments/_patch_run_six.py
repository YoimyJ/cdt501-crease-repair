#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""[EN] Patch run_six.py to passthrough --crease / --op to step4_repair.
[中] 给 run_six.py 加 --crease / --op 透传。"""
import sys

src, dst = sys.argv[1], sys.argv[2]
s = open(src, encoding="utf-8").read()

A1 = '    ap.add_argument("--face", action="store_true", help="启用 GFPGAN 人脸分支(步骤④b)")\n'
assert s.count(A1) == 1
B1 = A1 + '''    ap.add_argument("--crease", default="", help="passthrough: tophat|frangi")
    ap.add_argument("--op", default="", help="passthrough: median|directional")
'''

A2 = '    run("step4_repair.py", ["--root", a.outdir])\n'
assert s.count(A2) == 1
B2 = '''    s4 = ["--root", a.outdir]
    if a.crease:
        s4 += ["--crease", a.crease]
    if a.op:
        s4 += ["--op", a.op]
    run("step4_repair.py", s4)
'''

s = s.replace(A1, B1).replace(A2, B2)
open(dst, "w", encoding="utf-8").write(s)
print("PATCHED", dst, len(s))
