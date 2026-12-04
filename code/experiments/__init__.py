# -*- coding: utf-8 -*-
"""[EN] Individual module: ridge-guided crease repair, mounted at stage 4.
[中] 个人模块：脊线引导的折痕修复，挂载在步骤④。

[EN] Public API
[中] 对外接口
    crease_ridge.detect(gray)                    -> (resp, band, theta)
    crease_ridge.band_from_response(resp)        -> uint8 0/255
    crease_ridge.orient_field(resp)              -> float32 radians (normal)
    directional_fill.directional_fill(img, band, theta) -> uint8 BGR
    eval_crease.measure(before, after, band)     -> dict of metrics
"""
