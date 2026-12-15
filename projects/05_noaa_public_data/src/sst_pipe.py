# -*- coding: utf-8 -*-
"""P2 公共管道：读场 -> 按时间切分 -> 归一化（只用训练段）-> 造遮挡考卷。"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import DATA_PROC
from src.splits import patch_mask, stripe_mask, time_split


def load():
    d = np.load(DATA_PROC / "sst_scs.npz", allow_pickle=True)
    sst = d["sst"].astype("float32")          # (T,H,W)
    ocean = d["ocean"].astype(bool)
    return dict(sst=sst, lat=d["lat"], lon=d["lon"], ocean=ocean, time=d["time"])


def split_and_norm(d, ratio=(0.7, 0.15, 0.15), embargo: int = 5):
    tr, va, te = time_split(len(d["sst"]), ratio, embargo)
    oc = d["ocean"]
    # 关键：均值和方差只从"训练段 + 海洋格点"算。
    # 拿全体数据的统计量去标准化，验证集的信息就漏进训练了（图里第 4 条坑位）。
    mu = float(np.nanmean(d["sst"][tr][:, oc]))
    sd = float(np.nanstd(d["sst"][tr][:, oc]))
    # 陆地写成 0（而不是 NaN）：后面做"四邻域平均"类填充时，NaN 会顺着邻居一路污染整片洞，
    # 表现为 RMSE 变成 1e100 这种荒唐值。陆地一律 0，再用 ocean 掩膜把它排除在损失/指标之外。
    z = (d["sst"] - mu) / sd
    d["z"] = np.where(oc, z, 0.0).astype("float32")
    d["mu"], d["sd"] = mu, sd
    d["split"] = (tr, va, te)
    return d


def make_input(z, ocean, mask, use_mask_ch=True, doy=None):
    """拼一个 (C,H,W) 输入。遮挡处的值置 0（=训练集均值），另一通道告诉网络"这里没数据"。"""
    x = np.where(mask, 0.0, z)
    x = np.where(ocean, x, 0.0)
    chans = [x]
    if use_mask_ch:
        chans.append((~mask & ocean).astype("float32"))   # 1=有观测
    if doy is not None:
        chans.append(np.full_like(z, np.sin(2 * np.pi * doy / 365), dtype="float32"))
        chans.append(np.full_like(z, np.cos(2 * np.pi * doy / 365), dtype="float32"))
    return np.stack(chans).astype("float32")


def sample_mask(kind: str, h: int, w: int, frac: float, rng):
    if kind == "patch":
        return patch_mask(h, w, patch=8, frac=frac, rng=rng)
    return stripe_mask(h, w, width=3, frac=frac, rng=rng)


# ---------------------------------------------------------------- 基线：填充
def nearest_fill(z, mask, ocean):
    from scipy import ndimage
    idx = ndimage.distance_transform_edt(mask, return_distances=False, return_indices=True)
    return z[tuple(idx)]


def laplace_fill(z, mask, ocean, iters: int = 800, omega: float = 1.0):
    """在遮挡区解 Laplace 方程（四邻域平均的 SOR 迭代）。

    这就是"平滑插值"的严格版本 —— 双线性/双三次在视觉上和它几乎一样，
    因为它只保证 C0/C1 连续，不会凭空造出锋面。拿它当基线，
    模型必须证明自己能"补出梯度"，而不是"补出一片糊的暖水"。
    """
    f = nearest_fill(z, mask, ocean).astype("float64")
    f[~ocean] = 0.0
    hole = mask & ocean
    for _ in range(iters):
        fn = f.copy()
        fn[1:-1, 1:-1] = (f[:-2, 1:-1] + f[2:, 1:-1] + f[1:-1, :-2] + f[1:-1, 2:]) / 4.0
        # omega=1 就是纯 Jacobi 平均：稳定但慢；SOR 取 1.6 在"洞连着海边界"时容易发散
        f[hole] = (1 - omega) * f[hole] + omega * fn[hole]
    return f