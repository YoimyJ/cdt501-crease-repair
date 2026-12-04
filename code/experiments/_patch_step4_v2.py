#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""[EN] Patch v2: allow --op directional together with --crease tophat (Plan 2).
[中] 补丁 v2：允许 --crease tophat 与 --op directional 组合（方案②）。"""
import sys

src, dst = sys.argv[1], sys.argv[2]
s = open(src, encoding="utf-8").read()

A1 = "import cv2\nimport numpy as np\n"
assert s.count(A1) == 1
B1 = A1 + '''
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
'''

A2 = '    ap.add_argument("--no-face", action="store_true", help="关闭人脸避让(仅调试用)")\n'
assert s.count(A2) == 1
B2 = A2 + '''    ap.add_argument("--crease", choices=["tophat", "frangi"], default="tophat",
                    help="ridge source: group top-hat or individual Frangi")
    ap.add_argument("--op", choices=["median", "directional"], default="median",
                    help="filler: group multi-scale median or individual directional")
'''

A3 = '''            mm = cv2.imread(x["model"], cv2.IMREAD_GRAYSCALE)
            ridge = cv2.bitwise_and(ridge_mask(mm), hard)
            cand = local_rebuild(out, ridge)
'''
assert s.count(A3) == 1
B3 = '''            if a.crease == "frangi":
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
'''

s = s.replace(A1, B1).replace(A2, B2).replace(A3, B3)
open(dst, "w", encoding="utf-8").write(s)
print("PATCHED", dst, len(s))
