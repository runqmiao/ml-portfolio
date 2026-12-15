# -*- coding: utf-8 -*-
"""大尺度海平面代理特征（P1 第 24–26 步用）。

3.18 已经证伪了"再补一版局地气象/NCEP 环流就能救关岛"这条思路。
关岛真正的缺口在**大尺度海面高度**：关岛在赤道西太平洋暖池边缘，
ENSO 期间暖池整体升降 20–30 cm，而局地气压风对这个信号的解释度接近 0。

这里做 3 个通道（全部只用训练段标定，避免未来信息泄漏）：
  1. kwajalein —— 马绍尔群岛 Kwajalein 站的亚潮余水位（谐波扣掉 + 39h 低通）
  2. wake      —— Wake Island 同处理
  3. oni       —— NOAA CPC 的 Oceanic Niño Index（月值线性插到逐时）

**必须写清楚的局限**：这是"岛站水位代理"，不是卫星高度计 SSH。
岛站自身也含局地风生信号，两者相关性不是纯 ENSO；且 Kwajalein 离关岛 2600 km，
用它当"上游"在动力上并不严格（赤道流系里关岛更靠西）。文档里按"大尺度代理"表述。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import DATA_PROC, DATA_RAW, STATIONS
from src.splits import time_split

CACHE = DATA_PROC / "p1_basin_feats.npz"
NAMES = ["kwajalein", "wake", "oni"]
WIN = 39


def lowpass(a, w=WIN):
    v = np.isfinite(a).astype("float64")
    x = np.where(np.isfinite(a), a, 0.0)
    num = np.convolve(x, np.ones(w), mode="same")
    den = np.convolve(v, np.ones(w), mode="same")
    out = np.where(den > w * 0.5, num / np.maximum(den, 1), np.nan)
    out[:w] = np.nan
    out[-w:] = np.nan
    return out


def _oni_hourly(idx: pd.DatetimeIndex) -> np.ndarray:
    t = pd.read_csv(DATA_RAW / "oni.txt", sep=r"\s+")
    # DJF/JFM/.../NDJ：三个月滑动平均，标到中间那个月
    mid = {"DJF": 1, "JFM": 2, "FMA": 3, "MAM": 4, "AMJ": 5, "MJJ": 6,
           "JJA": 7, "JAS": 8, "ASO": 9, "SON": 10, "OND": 11, "NDJ": 12}
    t["m"] = t["SEAS"].map(mid)
    t["ts"] = pd.to_datetime(dict(year=t["YR"], month=t["m"], day=15), utc=True)
    s = t.set_index("ts")["ANOM"].sort_index()
    s = pd.to_numeric(s, errors="coerce").dropna()
    # 月值之间线性插值到逐时（ONI 本身是 3 个月平均，插值不会凭空造出高频信息）
    x = np.arange(len(idx))
    xt = (idx.view("int64") / 3.6e12)          # 小时数
    return np.interp(xt, s.index.view("int64") / 3.6e12, s.to_numpy(), left=np.nan, right=np.nan)


def build(n_hours: int, force: bool = False):
    """返回 (T, K) float32 与通道名。"""
    if CACHE.exists() and not force:
        z = np.load(CACHE)
        arr = z["arr"]
        if arr.shape[0] == n_hours:
            return arr, list(z["names"])
        # 长度不一致（换了时间轴）就重建，别硬切片糊过去
    from src import baselines as B
    don = pd.read_pickle(DATA_PROC / "p1_donor_wl.pkl")
    don = don.reindex(pd.date_range("2015-01-01", periods=n_hours, freq="h", tz="UTC"))
    tr, _, _ = time_split(n_hours)
    t = np.arange(n_hours, dtype="float64")
    cols = []
    for c in don.columns:
        y = don[c].to_numpy("float64")
        m = np.isfinite(y)
        m[tr.stop:] = False                    # 调和常数只用训练段（和 15 号同口径）
        co = B.harmonic_coef(t, y, m)
        h = B.harmonic_apply(co, t) if co is not None else np.zeros_like(y)
        cols.append(lowpass(y - h, WIN))
    cols.append(_oni_hourly(don.index))
    arr = np.stack(cols, axis=1).astype("float32")
    np.savez_compressed(CACHE, arr=arr, names=np.array(NAMES))
    return arr, NAMES


if __name__ == "__main__":
    a, n = build(87672, force=True)
    print(a.shape, n)
    for k, name in enumerate(n):
        print(f"  {name:11s} 有效 {np.isfinite(a[:,k]).mean():.1%}  σ={np.nanstd(a[:,k]):.3f}")