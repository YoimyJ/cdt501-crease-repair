#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""[EN] Patch step4_repair to accept --op iterwide. Idempotent.
[中] 给 step4_repair 增加 --op iterwide，可重复执行。"""
import re
P = "/root/oldphoto/pipeline/step4_repair.py"
s = open(P, encoding="utf-8").read()

if "--op iterwide" in s or '"iterwide"' in s:
    print("already patched")
    raise SystemExit(0)

# [EN] 1) optional import
s = s.replace(
    "    from indiv.directional_fill import directional_fill\n",
    "    from indiv.directional_fill import directional_fill\n    from indiv.med_itergate import local_rebuild_iterwide\n", 1)

# [EN] 2) argparse choices
s = s.replace('choices=["median", "directional"], default="median"',
              'choices=["median", "directional", "iterwide"], default="median"')
s = s.replace('help="filler: group multi-scale median or individual directional")',
              'help="filler: group median / directional / iterwide(IW-WK)")')

# [EN] 3) dispatch
s = s.replace(
    '            if a.op == "directional":',
    '            if a.op == "iterwide":\n'
    '                if not _INDIV:\n'
    '                    sys.exit("--op iterwide requires the indiv/ module")\n'
    '                cand = local_rebuild_iterwide(out, ridge)\n'
    '            elif a.op == "directional":', 1)

open(P, "w", encoding="utf-8").write(s)
print("patched ok")