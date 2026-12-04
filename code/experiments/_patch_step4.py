#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""[EN] Patch step4_repair.py to mount the indiv/ module. Refuses on ambiguous anchors.
[中] 给 step4_repair.py 打挂载补丁；锚点不唯一就拒绝执行。"""
import sys

SRC = sys.argv[1]
DST = sys.argv[2]
s = open(SRC, encoding="utf-8").read()

# ---- 1. plug-in loader -------------------------------------------------
A1 = "import cv2\nimport numpy as np\n"
assert s.count(A1) == 1, "anchor 1 not unique"
B1 = A1 + '''
# [EN] Optional individual module mount (stage 4 only). Absent -> group behaviour.
# [中] 可选个人模块挂载（仅步骤④）；缺失时退回团队行为。
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
try:
    from indiv.crease_ridge import detect
    from indiv.directional_fill import directional_fill
    _INDIV = True
except ImportError:
    _INDIV = False
'''

# ---- 2. two switches ----------------------------------------------------
A2 = '    ap.add_argument("--no-face", action="store_true", help="关闭人脸避让(仅调试用)")\n'
assert s.count(A2) == 1, "anchor 2 not unique"
B2 = A2 + '''    ap.add_argument("--crease", choices=["tophat", "frangi"], default="tophat",
                    help="ridge detector: group top-hat or individual Frangi")
    ap.add_argument("--op", choices=["median", "directional"], default="median",
                    help="filler: group multi-scale median or individual directional")
'''

# ---- 3. dispatch --------------------------------------------------------
A3 = '''            mm = cv2.imread(x["model"], cv2.IMREAD_GRAYSCALE)
            ridge = cv2.bitwise_and(ridge_mask(mm), hard)
            cand = local_rebuild(out, ridge)
'''
assert s.count(A3) == 1, "anchor 3 not unique"
B3 = '''            if a.crease == "frangi":
                if not _INDIV:
                    sys.exit("--crease frangi requires the indiv/ module")
                gray = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
                _, band, theta = detect(gray)
                ridge = cv2.bitwise_and(band, hard)
                if a.op == "directional":
                    cand = directional_fill(out, ridge, theta)
                else:
                    cand = local_rebuild(out, ridge)
                extra.update(crease="frangi", op=a.op, band_px=int((band > 0).sum()))
            else:
                mm = cv2.imread(x["model"], cv2.IMREAD_GRAYSCALE)
                ridge = cv2.bitwise_and(ridge_mask(mm), hard)
                cand = local_rebuild(out, ridge)
'''

s = s.replace(A1, B1).replace(A2, B2).replace(A3, B3)
open(DST, "w", encoding="utf-8").write(s)
print("PATCHED", DST, "bytes", len(s))
