#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""indiv/directional_fill.py — cross-ridge directional interpolation
[EN] A crease is a luminance step ACROSS the ridge, so the fill must interpolate
     along the ridge NORMAL, never average along the tangent. Sampling only two
     points on the normal (the nearest clean pixels on each flank) removes the
     step while leaving along-ridge texture untouched.
[中] 折痕是跨脊的亮度台阶，因此填充必须沿脊法向插值，绝不能沿切向平均。
     只取法向两侧最近的干净像素做插值，既能消掉台阶，又不动沿脊方向的纹理。

[EN] History: an earlier version took a 1-D median along the tangent. It left the
     step untouched and, with a +-15 px window, sampled the opposite flank and
     stitched a new edge (measured: normal-gradient rose from 17.3 to 50.8 on
     c_036). That is why the direction is now hard-coded to the normal.
[中] 历史：早期版本沿切向做一维中值，台阶不动，且 ±15 px 窗口会采到对侧，
     拼出新边缘（实测 c_036 法向梯度从 17.3 升到 50.8）。故方向改为法向。
"""
import numpy as np
import cv2


def _unit(theta):
    """[EN] Normal unit vectors from the orientation field. / [中] 由方向场取法向单位向量。"""
    return np.cos(theta).astype(np.float32), np.sin(theta).astype(np.float32)


def directional_fill(img, band, theta, win=15, n_samples=21, feather=1.2, skirt=1.0):
    """[EN] Fill inside band by interpolating the two flank pixels on the normal.
    [中] 用脊法向两侧的干净像素插值，填充 band 内部。

    img   : BGR uint8
    band  : uint8 0/255, ridge band
    theta : float32 radians, NORMAL orientation
    win   : cap on the search distance along the normal, in pixels
    skirt : extra pixels past the band edge, skipping the feathered rim
    """
    assert img.shape[:2] == band.shape == theta.shape
    m = (band > 0).astype(np.uint8)
    if int(m.sum()) == 0:
        return img.copy()

    h, w = band.shape
    # [EN] distance to the band edge = half width of the ridge at each pixel
    # [中] 到带边的距离，即每个像素处的半脊宽
    d = cv2.distanceTransform(m, cv2.DIST_L2, 5)
    t = np.clip(d + 1.0, 2.0, float(win)).astype(np.float32)

    cx, cy = _unit(theta)
    X, Y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))

    # [EN] Several samples ON THE NORMAL, then a MEDIAN. A two-point mean fails
    #      because it drags the opposite flank's dark trough into the average
    #      (measured on c_036: ref=197 where the clean background was 204).
    #      A median over 7 normal samples rejects those outliers, which is exactly
    #      why the group's 2-D median works and a 2-point mean does not.
    # [中] 在法向上取多个样本后取中值。两点均值会把对侧暗槽拉进来
    #      （c_036 实测 ref=197，而干净背景是 204）。7 点法向中值可剔除离群值，
    #      这也正是团队二维中值有效、而两点均值无效的原因。
    n = int(n_samples) | 1
    offs = np.linspace(-1.0, 1.0, max(3, n)).astype(np.float32)
    stack = []
    for k in offs:
        stack.append(cv2.remap(img, X + k * t * cx, Y + k * t * cy, cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_REFLECT).astype(np.float32))
    ref = np.median(np.stack(stack, axis=0), axis=0)

    # [EN] Ramp in over the skirt. At the band edge the two flank samples average
    #      to the mid-step value, which differs from the single-sided outside pixel
    #      by half a step; blending that in directly leaves a hard seam at the rim.
    #      alpha = 0 on the rim keeps the composite continuous with the outside.
    # [中] 在 skirt 距离内渐变。带边缘处两侧均值等于台阶中点，与带外单侧原值
    #      相差半个台阶；直接混入会在带边留硬缝。alpha 在边缘取 0 保证连续性。
    alpha = np.clip(d / max(float(skirt), 1e-6), 0.0, 1.0)[:, :, None].astype(np.float32)
    base = img.astype(np.float32)
    mix = np.clip(np.rint(base * (1.0 - alpha) + ref * alpha), 0, 255).astype(np.uint8)
    mix[band == 0] = img[band == 0]
    return mix


def fill_with_detection(img, gray=None, win=15, **detect_kw):
    """[EN] Convenience wrapper: detect then fill. / [中] 检测 + 填充的便捷封装。"""
    from indiv.crease_ridge import detect
    if gray is None:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, band, theta = detect(gray, **detect_kw)
    return directional_fill(img, band, theta, win=win), band
