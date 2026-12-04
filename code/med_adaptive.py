#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""indiv/med_adaptive.py — 带宽自适应的中值重建 (adaptive-scale median rebuild)
[EN] Rationale: Hwang & Haddad (1995) showed that a median filter with a *variable*
     window removes impulses of unknown size while preserving sharpness, whereas a
     fixed window either under-reaches (leaves the defect) or over-smooths.
     A crease is exactly a defect of unknown width, so the window should follow the
     local ridge half-width instead of being pinned at 5/9/15.
[中] 依据：Hwang & Haddad (1995) 指出，中值滤波的窗口若能**自适应变化**，就能在
     去除尺寸未知的脉冲的同时保住锐度；固定窗口则要么够不着（残留），要么过度平滑。
     折痕正是"宽度未知的破损"，所以窗口应跟随局部半脊宽，而不是钉死在 5/9/15。

[EN] Half-width is read off a Euclidean distance transform of the band, so no extra
     model is introduced: the band is still the group's model mask.
[中] 半脊宽由 band 的欧氏距离变换直接读出，不引入任何新模型：band 仍是团队的模型掩码。

[EN] Region of effect is unchanged. Outside the band the output is bit-identical to
     the input, which keeps the group's zero-change-outside audit contract intact.
[中] 作用域不变。band 之外逐比特等于输入，团队的"声明区外零改动"审计契约不受影响。
"""
import numpy as np
import cv2


def half_width(ridge):
    """[EN] Euclidean distance to the band edge = local ridge half-width in px.
    [中] 到 band 边界的欧氏距离 = 局部半脊宽（像素）。"""
    m = (ridge > 0).astype(np.uint8)
    return cv2.distanceTransform(m, cv2.DIST_L2, 5).astype(np.float32)


def _cascade_median(img, w, ks):
    """[EN] Group behaviour: sequential median restricted to the band.
    [中] 团队行为：带内顺序中值（逐级复合）。"""
    b = img.astype(np.float32)
    for k in ks:
        b = b * (1 - w) + cv2.medianBlur(b.astype(np.uint8), k).astype(np.float32) * w
    return b


def _inpaint_tail(b, ridge, w, inpaints):
    """[EN] Group inpaint tail, kept so the narrow-band behaviour is unchanged.
    [中] 团队 inpaint 尾段，保留以维持窄带行为不变。"""
    for r, k in inpaints:
        m = cv2.erode(ridge, np.ones(k, np.uint8))
        b = b * (1 - w) + cv2.inpaint(b.astype(np.uint8), m, r, cv2.INPAINT_NS).astype(np.float32) * w
    return b


def local_rebuild_adaptive(pre, ridge, d_lo=2.5, d_hi=5.0,
                           narrow_ks=(5, 9, 15), wide_ks=(25, 41),
                           inpaints=((2, (9, 9)), (3, (5, 5))), tail=True):
    """[EN] Median rebuild whose window follows the local ridge half-width.
    [中] 窗口随局部半脊宽变化的中值重建。

    d_lo / d_hi : half-width breakpoints in px; below d_lo the group cascade is used
                  verbatim, above d_hi the widest kernel is used, and in between the
                  two are blended linearly so no seam appears at the breakpoint.
    [中] d_lo / d_hi：半脊宽分界（像素）。d<d_lo 完全沿用团队级联；d>d_hi 用最大核；
         两者之间线性混合，避免分界处出现硬缝。
    """
    m = ridge > 0
    if not m.any():
        return pre.copy()
    w = m[:, :, None].repeat(3, axis=2).astype(np.float32)
    base = pre.astype(np.float32)

    d = half_width(ridge)
    # [EN] u=0 -> group cascade, u=1 -> widest kernel. Continuous, so no visible step.
    # [中] u=0 走团队级联，u=1 走最大核。连续过渡，不留可见台阶。
    u = np.clip((d - float(d_lo)) / max(1e-6, float(d_hi) - float(d_lo)), 0.0, 1.0)
    u = u[:, :, None].astype(np.float32)

    b = _cascade_median(pre, w, narrow_ks)

    k25, k41 = wide_ks
    m25 = cv2.medianBlur(pre, k25).astype(np.float32)
    m41 = cv2.medianBlur(pre, k41).astype(np.float32)
    # [EN] interpolate between the two wide kernels by the same u
    # [中] 两个大核之间用同一个 u 插值
    strong = m25 * (1 - u) + m41 * u

    out = b * (1 - u) + strong * u
    if tail:
        out = _inpaint_tail(out, ridge, w, inpaints)

    # [EN] hard restore outside the band: bit-identical to input
    # [中] band 外硬还原：与输入逐比特一致
    out = base * (1 - w) + out * w
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def kernel_map(ridge, d_lo=2.5, d_hi=5.0, narrow=15, wide=(25, 41)):
    """[EN] Effective kernel size per pixel, for figures and for the report.
    [中] 逐像素等效核尺寸，供出图与报告使用。"""
    d = half_width(ridge)
    u = np.clip((d - float(d_lo)) / max(1e-6, float(d_hi) - float(d_lo)), 0.0, 1.0)
    return (narrow * (1 - u) + (wide[0] * (1 - u) + wide[1] * u) * u).astype(np.float32)