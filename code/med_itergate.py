#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""[EN] IW-WK: Iterative + Width-gated Wide Kernel crease rebuild (personal branch, stage 4).
[中] IW-WK：迭代 + 宽度门控宽核的折痕重建（个人支路，仅步骤④）。

Two changes on top of the group operator `local_rebuild`:
  (1) run the group cascade twice inside the same band  -> suppresses the residual
      step that one pass leaves behind;
  (2) where the measured ridge half-width exceeds `half_min`, apply a single wide
      median (default 31) feathered back into the band -> closes 12-25 px creases
      that the group's (5,9,15) kernels cannot span.
Both are confined to `ridge`, so every pixel outside the declared band stays
bit-identical to its input, which keeps the stage-6 audit intact.

在团队算子 `local_rebuild` 之上只改两处：
  (1) 同一条带内把团队级联跑两遍 —— 压掉单遍残留的台阶；
  (2) 实测半脊宽超过阈值的像素，补一次宽核中值（默认 31）并羽化回带内 —— 收口
      团队 (5,9,15) 核跨不过去的 12–25 px 宽折痕。
两者都限制在 `ridge` 内，带外像素逐比特等于输入，步骤⑥审计不受影响。
"""
import cv2
import numpy as np

__all__ = ["local_rebuild", "width_alpha", "local_rebuild_iterwide"]


def local_rebuild(pre, ridge, med_ks=(5, 9, 15), inpaints=((2, (9, 9)), (3, (5, 5)))):
    """[EN] Verbatim copy of the group operator, so this module is self-contained.
    [中] 逐字复制团队算子，保证本模块可独立调用。"""
    w = (ridge > 0)[:, :, None].repeat(3, axis=2).astype(np.float32)
    b = pre.astype(np.float32)
    for k in med_ks:
        b = b * (1 - w) + cv2.medianBlur(b.astype(np.uint8), k).astype(np.float32) * w
    for r, k in inpaints:
        m = cv2.erode(ridge, np.ones(k, np.uint8))
        b = b * (1 - w) + cv2.inpaint(b.astype(np.uint8), m, r, cv2.INPAINT_NS).astype(np.float32) * w
    return np.clip(np.rint(b), 0, 255).astype(np.uint8)


def width_alpha(ridge, half_min=5.0, dilate=9, feather=3.0, ramp=1.5):
    """[EN] Soft gate in [0,1] that opens on wide ridge cores, hard-zero outside the band.
    [中] 宽核芯软门控，取值 [0,1]，带外强制为 0。

    half-width comes from a distance transform: for a ridge of full width W the
    centre pixel reads W/2, so `half_min=5` fires on W>=10 px creases.
    半脊宽由距离变换给出：全宽 W 的脊，其中心像素值即 W/2，故 half_min=5 对应 W>=10。
    """
    b = (ridge > 0).astype(np.uint8)
    if b.sum() == 0:
        return None
    dist = cv2.distanceTransform(b, cv2.DIST_L2, 5)
    # [EN] smooth ramp instead of a hard cut, to avoid a new seam at the gate boundary
    # [中] 用平滑斜坡代替硬阈值，避免门控边界造出新的台阶
    a = np.clip((dist - half_min) / max(1e-6, ramp) + 0.5, 0.0, 1.0)
    if a.max() <= 0:
        return None
    a = cv2.dilate(a, np.ones((dilate, dilate), np.float32))
    a = cv2.GaussianBlur(a, (0, 0), feather)
    return np.clip(a, 0, 1) * b


def local_rebuild_iterwide(pre, ridge, passes=2, half_min=5.0, wk=31,
                           dilate=9, feather=3.0, ramp=1.5):
    """[EN] Main entry. Returns BGR uint8; outside-band pixels equal `pre` exactly.
    [中] 主入口。返回 BGR uint8；带外像素与 `pre` 逐比特一致。"""
    out = pre
    for _ in range(max(1, int(passes))):
        out = local_rebuild(out, ridge)
    a = width_alpha(ridge, half_min, dilate, feather, ramp)
    if a is None:
        return out
    mp = cv2.medianBlur(out, int(wk))
    w = a[:, :, None].astype(np.float32)
    res = out.astype(np.float32) * (1 - w) + mp.astype(np.float32) * w
    # [EN] hard restore outside the band: guarantees bit-exact no-op there
    # [中] 带外硬还原：保证逐比特不变
    keep = (ridge > 0)[:, :, None]
    res = np.where(keep, res, pre.astype(np.float32))
    return np.clip(np.rint(res), 0, 255).astype(np.uint8)