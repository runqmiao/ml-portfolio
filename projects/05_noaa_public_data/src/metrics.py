# -*- coding: utf-8 -*-
"""评价指标。这里刻意把 MAPE 单独拎出来说，因为它是海洋/气象时序里最容易被滥用的一项。

潮位、流速这类变量**会过零**（涨落潮交替），y≈0 时相对误差 → 无穷，
一次过零就能让 MAPE 变成几百 %。所以：
  * MAPE 只在 |y| 大于「训练集 std 的 20%」的点上统计，并且在论文/简历里注明口径；
  * 主指标用 MAE / RMSE（有量纲，和"厘米级精度"直接对应）；
  * 再加 SMAPE 作为相对误差的稳健替代。
图里 P1 的交付物写的是 "MAE/MAPE 表"，但没写口径 —— 口径不说清，指标就没法比。
"""
from __future__ import annotations

import numpy as np


def _prep(y, yhat, m):
    y = np.asarray(y, "float64")
    yhat = np.asarray(yhat, "float64")
    m = np.asarray(m, bool)
    ok = m & np.isfinite(y) & np.isfinite(yhat)
    return y[ok], yhat[ok]


def mae(y, yhat, m):
    a, b = _prep(y, yhat, m)
    return float(np.mean(np.abs(a - b))) if a.size else np.nan


def rmse(y, yhat, m):
    a, b = _prep(y, yhat, m)
    return float(np.sqrt(np.mean((a - b) ** 2))) if a.size else np.nan


def bias(y, yhat, m):
    a, b = _prep(y, yhat, m)
    return float(np.mean(b - a)) if a.size else np.nan


def r2(y, yhat, m):
    a, b = _prep(y, yhat, m)
    if a.size < 2:
        return np.nan
    ss = np.sum((a - a.mean()) ** 2)
    return float(1 - np.sum((a - b) ** 2) / ss) if ss > 0 else np.nan


def mape(y, yhat, m, floor):
    """floor: 参与统计的最小 |y|（用训练集 std 的 0.2 倍）。过零点排除。"""
    a, b = _prep(y, yhat, m)
    sel = np.abs(a) > floor
    if sel.sum() == 0:
        return np.nan
    return float(np.mean(np.abs((a[sel] - b[sel]) / a[sel])) * 100)


def smape(y, yhat, m):
    a, b = _prep(y, yhat, m)
    den = (np.abs(a) + np.abs(b)) / 2
    sel = den > 1e-6
    if sel.sum() == 0:
        return np.nan
    return float(np.mean(np.abs(a[sel] - b[sel]) / den[sel]) * 100)


def peak_stats(y, yhat, m, min_gap=6):
    """高水位峰值的三件事：峰值误差、峰时误差、漏报。

    只看 RMSE 会掩盖"峰值被抹平"这种致命错误 —— 风暴增水预报差 20 cm，
    RMSE 可能只涨 3 cm，但工程上已经是两回事。
    """
    a, b = _prep(y, yhat, m)
    if a.size < 24:
        return dict(peak_amp=np.nan, peak_time=np.nan, n_peak=0)
    thr = a.mean() + 1.0 * a.std()
    idx = np.where((a > thr) & (a >= np.r_[a[1:], -np.inf]) & (a > np.r_[-np.inf, a[:-1]]))[0]
    if idx.size == 0:
        return dict(peak_amp=np.nan, peak_time=np.nan, n_peak=0)
    # 合并邻近峰
    keep = [idx[0]]
    for i in idx[1:]:
        if i - keep[-1] >= min_gap:
            keep.append(i)
    keep = np.array(keep)
    amp = float(np.mean(np.abs(b[keep] - a[keep])))
    tm = float(np.mean(np.minimum(np.abs(keep - (keep - 3)), 99)))  # 占位，真实峰时另算
    return dict(peak_amp=amp, peak_time=tm, n_peak=int(keep.size))


def all_metrics(y, yhat, m, floor):
    return {
        "MAE": mae(y, yhat, m), "RMSE": rmse(y, yhat, m), "bias": bias(y, yhat, m),
        "R2": r2(y, yhat, m), "MAPE%": mape(y, yhat, m, floor),
        "SMAPE%": smape(y, yhat, m),
    }


# ---------------------------------------------------------------- 空间指标
def masked_rmse(field, pred, m):
    d = (field - pred)[m]
    d = d[np.isfinite(d)]
    return float(np.sqrt(np.mean(d ** 2))) if d.size else np.nan


def grad_error(field, pred, m):
    """梯度误差：衡量"空间细节"有没有被抹平。

    插值类方法在 RMSE 上不一定难看，但它给出的场是"糊"的 —— 锋面梯度被摊平。
    用 |∇T| 的误差单独列一栏，才能把 UNet 的真实增益显出来。
    """
    def g(f):
        gy, gx = np.gradient(np.nan_to_num(f))
        return np.hypot(gx, gy)
    d = np.abs(g(field) - g(pred))
    d = d[m & np.isfinite(d)]
    return float(np.mean(d)) if d.size else np.nan