# -*- coding: utf-8 -*-
"""[EN] Rename figure assets to self-describing names and record the mapping.
[中] 把图件改为语义化命名，并生成新旧对照表。"""
import os
import shutil
from pathlib import Path

FIG = Path(r'D:\Study_Mid\501\Group\环境\老照片修复\个人\indiv\figures')
IND = FIG.parent

report_dir = FIG / 'report'
overview_dir = FIG / 'overview'
pairs_dir = FIG / 'pairs'
dep_dir = FIG / '_deprecated'
for d in (report_dir, overview_dir, pairs_dir, dep_dir):
    d.mkdir(exist_ok=True)

moves = []


def mv(src, dst):
    src, dst = Path(src), Path(dst)
    if src.exists():
        if dst.exists():
            dst.unlink()
        shutil.move(str(src), str(dst))
        moves.append((src.relative_to(FIG).as_posix(), dst.relative_to(FIG).as_posix()))


# [EN] the three figures cited in the report / [中] 报告正文引用的三张图
fig_map = {
    'visdiff/c_046_visdiff.jpg': 'Fig1_crease-removal_c046_group-vs-IW-WK_diff-x8.jpg',
    'visdiff/c_091_visdiff.jpg': 'Fig2_wide-fold_c091_group-vs-IW-WK_diff-x8.jpg',
    'visdiff/c_050_visdiff.jpg': 'Fig3_face-preservation_c050_group-vs-IW-WK_diff-x8.jpg',
    'visdiff/c_036_visdiff.jpg': 'Fig4_texture-cost_c036_group-vs-IW-WK_diff-x8.jpg',
}
for s, d in fig_map.items():
    mv(FIG / s, report_dir / d)

# [EN] overview sheets / [中] 总览图
overview_map = {
    'cmp8/cmp8_grid.jpg': 'overview_8crease-candidates_triptych_group-vs-IW-WK.jpg',
    'cmp8/cmp8_grid_small.jpg': 'overview_8crease-candidates_triptych_group-vs-IW-WK_small.jpg',
    'cmp8/cmp8_AB_1.jpg': 'overview_8crease-candidates_pairs-part1-c024-c046_group-vs-IW-WK.jpg',
    'cmp8/cmp8_AB_2.jpg': 'overview_8crease-candidates_pairs-part2-c050-c095_group-vs-IW-WK.jpg',
}
for s, d in overview_map.items():
    mv(FIG / s, overview_dir / d)

# [EN] superseded sheets kept out of the delivery surface / [中] 弃用版本移出交付面
for s in ('cmp8/cmp8_all.jpg', 'cmp8/cmp8_all_small.jpg'):
    mv(FIG / s, dep_dir / ('superseded_label-overlap_' + Path(s).name))

# [EN] per-image zoom pairs / [中] 逐图放大并排
IDS = ['c_024', 'c_030', 'c_036', 'c_046', 'c_050', 'c_086', 'c_091', 'c_095']
for i in IDS:
    mv(FIG / 'zoom8' / f'{i}_pair.jpg', pairs_dir / f'pair_{i}_group-vs-IW-WK_zoom3x.jpg')

# [EN] scripts renamed to verb-object / [中] 脚本改为动宾式命名
script_map = {
    '_vis_diff.py': 'make_fig_diff_heatmap.py',
    '_cmp8_grid.py': 'make_overview_triptych.py',
    '_cmp8_pair2.py': 'make_overview_pairs.py',
    '_zoom8.py': 'make_pairs_zoom.py',
}
for s, d in script_map.items():
    src, dst = IND / s, IND / d
    if src.exists():
        if dst.exists():
            dst.unlink()
        shutil.move(str(src), str(dst))
        moves.append((s, d))

for s in ('zoom8', 'visdiff'):
    p = FIG / s
    if p.exists() and not any(p.iterdir()):
        p.rmdir()

lines = ['| old | new |', '|---|---|'] + [f'| `{a}` | `{b}` |' for a, b in moves]
(FIG / 'README.md').write_text(
    '# Figure naming\n\n'
    'Pattern: `<role>_<subject>_<comparison>_<variant>.<ext>`\n\n'
    '- `FigN_*` — cited in the report, one figure per file\n'
    '- `overview_*` — multi-image contact sheets\n'
    '- `pair_*` — single image, group vs individual side by side\n'
    '- `_deprecated/` — superseded renders, do not cite\n\n'
    '## Rename log\n\n' + '\n'.join(lines) + '\n',
    encoding='utf-8')
print('\n'.join(f'{a} -> {b}' for a, b in moves))
print('total', len(moves))