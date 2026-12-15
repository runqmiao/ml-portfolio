# -*- coding: utf-8 -*-
"""考卷定义。基线和神经网络必须共用这一份，且必须**可复现**（同种子同缺口），
否则两边的指标不可比。图里「区分随机缺失与连续缺失」说的就是这里多出 4 张卷子。
"""
from __future__ import annotations

import numpy as np

from src.splits import block_mask, random_point_mask

# (显示名, 类型, 参数)
CASES = [
    ("随机 5%",  "rand", 0.05),
    ("随机 10%", "rand", 0.10),
    ("随机 20%", "rand", 0.20),
    ("连续 6h",  "block", 6),
    ("连续 24h", "block", 24),
    ("连续 72h", "block", 72),
    ("连续 168h", "block", 168),
]

CASE_KEYS = [c[0] for c in CASES]


def window_starts(n: int, L: int, stride: int):
    s = list(range(0, max(1, n - L), stride))
    return np.array(s, dtype=int)


def mask_for(case: str, kind: str, param, n_win: int, L: int, seed: int):
    """为 (情况, 站点) 生成 n_win 个长度为 L 的掩码，同一 seed 必然同一结果。"""
    rng = np.random.default_rng(seed)
    out = np.zeros((n_win, L), dtype=bool)
    for w in range(n_win):
        if kind == "rand":
            out[w] = random_point_mask(L, param, rng)
        else:
            out[w] = block_mask(L, int(param), rng)
    return out