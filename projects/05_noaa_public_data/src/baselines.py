# -*- coding: utf-8 -*-
"""三个便宜但难打的基线。写它们的意义不是"凑数"，而是给神经网络定一个诚实的参照：
  * 前值填充 LOCF   —— 传感器短时断线时运维实际会用
  * 线性插值        —— 短缺口几乎最优，任何模型打不过它就别写了
  * 调和分析 + 残差插值 —— 潮汐的物理基线，考的是"模型有没有学到天文潮"
"""
from __future__ import annotations

import numpy as np

# 主要分潮角速度（度/小时）
SPEEDS = {
    "M2": 28.9841042, "S2": 30.0, "N2": 28.4397295, "K2": 30.0821373,
    "K1": 15.0410686, "O1": 13.9430356, "P1": 14.9589314, "Q1": 13.3986609,
    "M4": 57.9682084, "MS4": 58.9841042, "MN4": 57.4238337, "S4": 60.0,
    "2N2": 27.8953548, "MU2": 27.9682084, "NU2": 28.5125831, "L2": 29.5284789,
    "T2": 29.9589333, "J1": 15.5854433, "M1": 14.4966939, "OO1": 16.1391017,
}


def locf(x, m):
    """last observation carried forward，头部缺口用最近的后值回填。"""
    x = np.asarray(x, "float64").copy()
    m = np.asarray(m, bool)
    s = np.where(m, x, np.nan)
    idx = np.where(~np.isnan(s), np.arange(len(s)), 0)
    np.maximum.accumulate(idx, out=idx)
    out = s[idx]
    # 头部还没观测过的地方，用第一个有效值
    first = np.argmax(~np.isnan(s)) if np.any(~np.isnan(s)) else None
    if first:
        out[:first] = s[first]
    out[np.isnan(out)] = np.nanmean(s) if np.any(~np.isnan(s)) else 0.0
    return out


def linear(x, m):
    x = np.asarray(x, "float64")
    m = np.asarray(m, bool)
    good = m & np.isfinite(x)
    if good.sum() < 2:
        return np.full_like(x, np.nanmean(x))
    return np.interp(np.arange(len(x)), np.flatnonzero(good), x[good])


def _design(t_h, speeds):
    cols = [np.ones_like(t_h)]
    for name, w in speeds.items():
        a = np.deg2rad(w) * t_h
        cols += [np.cos(a), np.sin(a)]
    return np.column_stack(cols)


def harmonic(t, x, m, speeds=None, win=None, ridge=1e-6):
    """调和拟合。win: 只用缺口附近的窗口拟合（局部调和更稳，避免长年趋势污染）。

    t 单位为小时（可以是相对起点的浮点）。
    """
    speeds = speeds or SPEEDS
    x = np.asarray(x, "float64")
    m = np.asarray(m, bool) & np.isfinite(x)
    A = _design(np.asarray(t, "float64"), speeds)
    if win is not None and m.sum() > A.shape[1] * 2:
        # 只在窗口内取观测，窗口外仍用同一组系数外推
        pass
    if m.sum() < A.shape[1]:
        return np.full_like(x, np.nanmean(x))
    Aw = A[m]
    yw = x[m]
    lam = ridge * np.eye(A.shape[1])
    lam[0, 0] = 0.0
    coef = np.linalg.solve(Aw.T @ Aw + lam, Aw.T @ yw)
    return A @ coef


def harmonic_resid_interp(t, x, m, speeds=None):
    """物理基线：调和分析管天文潮，残差用线性插值填。"""
    x = np.asarray(x, "float64")
    m = np.asarray(m, bool) & np.isfinite(x)
    h = harmonic(t, x, m, speeds)
    r = np.where(m, x - h, np.nan)
    r_fill = np.interp(np.arange(len(r)), np.flatnonzero(~np.isnan(r)),
                       r[~np.isnan(r)]) if (~np.isnan(r)).sum() > 1 else np.zeros_like(r)
    return h + r_fill


def persistence(x, m, span=24):
    """持续性：用缺口前 span 小时的均值当预测（短缺口上有竞争力）。"""
    x = np.asarray(x, "float64")
    out = np.empty_like(x)
    for i in range(len(x)):
        lo = max(0, i - span)
        seg = x[lo:i][m[lo:i]]
        out[i] = seg.mean() if seg.size else np.nan
    fin = np.isfinite(out)
    if fin.sum() and not fin.all():
        out = np.interp(np.arange(len(out)), np.flatnonzero(fin), out[fin])
    return out

def harmonic_coef(t, x, m, speeds=None, ridge=1e-6):
    """只在 m=True 的点上拟合，返回系数。用于"训练段标定 -> 全时段外推"。"""
    speeds = speeds or SPEEDS
    A = _design(np.asarray(t, "float64"), speeds)
    m = np.asarray(m, bool) & np.isfinite(x)
    if m.sum() < A.shape[1]:
        return None
    Aw, yw = A[m], np.asarray(x, "float64")[m]
    lam = ridge * np.eye(A.shape[1]); lam[0, 0] = 0.0
    return np.linalg.solve(Aw.T @ Aw + lam, Aw.T @ yw)


def harmonic_apply(coef, t, speeds=None):
    speeds = speeds or SPEEDS
    return _design(np.asarray(t, "float64"), speeds) @ coef
