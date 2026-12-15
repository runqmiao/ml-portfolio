# -*- coding: utf-8 -*-
"""时序/空间两类考卷的生成 + 切分。

图里「时序」那四条坑位全部落在这里：
  1. 切分不能 shuffle          -> time_split()
  2. 归一化只用训练集统计量    -> TrainScaler
  3. 区分随机缺失与连续缺失    -> random_point_mask() / block_mask()
  4. 掩码参与损失              -> 返回 (输入, 真值, 待评分位置)
"""
from __future__ import annotations

import numpy as np


# ---------------------------------------------------------------- 切分
def time_split(n: int, ratio=(0.70, 0.15, 0.15), embargo: int = 72):
    """按时间顺序切，并在相邻段之间挖掉 embargo 个点。

    为什么要有 embargo：滑窗有长度 L，训练集最后一个窗口会"看到"紧邻验证集的时刻。
    不加隔离，验证集的信息会从窗口边界漏进训练，指标虚高。
    """
    a = int(n * ratio[0])
    b = int(n * (ratio[0] + ratio[1]))
    return (slice(0, max(0, a - embargo)),
            slice(a, max(a, b - embargo)),
            slice(b, n))


class TrainScaler:
    """只用训练段算均值方差；NaN 不参与统计。"""

    def __init__(self, x: np.ndarray, idx: np.ndarray):
        self.mu = np.nanmean(x[idx], axis=0)
        self.sd = np.nanstd(x[idx], axis=0)
        self.sd[self.sd < 1e-6] = 1.0

    def __call__(self, x):
        return (x - self.mu) / self.sd

    def inv(self, z):
        return z * self.sd + self.mu


# ---------------------------------------------------------------- 考卷
def random_point_mask(shape, rate: float, rng: np.random.Generator):
    """随机散点缺失（模拟零星丢包/单点剔除）。"""
    shape = (shape,) if isinstance(shape, int) else shape
    return rng.random(shape) < rate


def block_mask(shape, seg: int, rng: np.random.Generator, n_block: int = 1, margin: int = 24):
    """连续缺口（模拟仪器停机、通信中断、浮标漂移）。

    这是真实浮标数据的主形态：一断就是几小时到几天，而不是随机掉点。
    只测随机点的论文，等于给自己出了一张比现实简单得多的考卷。

    关于长度上限（2026-12-15 修）：
        原来写的是 `seg = min(seg, t // 2)`，240 h 窗口下"168 h"的考卷实际只挖到 120 h，
        名字和内容不符。现在改成"两侧各留 margin 小时"，240 h 窗口能装下 168 h 的洞，
        窗口内仍有 72 h 上下文（与 27_长记忆.py 的口径一致）。
        seg ≤ t//2 时抽样方式保持不变，历史结果可复现。
    """
    shape = (shape,) if isinstance(shape, int) else shape
    t = shape[0]
    seg = int(min(seg, max(1, t - 2 * margin)))
    m = np.zeros(shape, dtype=bool)
    for _ in range(n_block):
        if seg <= t // 2:
            s = int(rng.integers(0, max(1, t - seg)))          # 短洞：沿用原抽样，保证可复现
        else:
            s = int(rng.integers(margin, max(margin + 1, t - seg - margin + 1)))  # 长洞：居中
        m[s:s + seg] = True
    return m


def mixed_mask(shape, rng: np.random.Generator, p_block: float = 0.5):
    """训练时混合两种缺口，让模型见过两种考卷。"""
    shape = (shape,) if isinstance(shape, int) else shape
    if rng.random() < p_block:
        seg = int(rng.choice([12, 24, 48, 72, 120]))
        return block_mask(shape, seg, rng)
    return random_point_mask(shape, float(rng.choice([0.05, 0.1, 0.2])), rng)


# ---------------------------------------------------------------- 空间考卷
def patch_mask(h: int, w: int, patch: int, frac: float, rng: np.random.Generator):
    """在格点场上随机盖掉若干个 patch×patch 的方块，模拟云遮挡/卫星扫描条带缺失。"""
    m = np.zeros((h, w), dtype=bool)
    need = int(frac * h * w)
    got = 0
    guard = 0
    while got < need and guard < 500:
        guard += 1
        i = rng.integers(0, max(1, h - patch))
        j = rng.integers(0, max(1, w - patch))
        if not m[i:i + patch, j:j + patch].all():
            m[i:i + patch, j:j + patch] = True
            got = int(m.sum())
    return m


def stripe_mask(h: int, w: int, width: int, frac: float, rng: np.random.Generator):
    """竖直条带缺失（卫星扫描条带 / 沿轨缺测），与方块遮挡的误差结构完全不同。"""
    m = np.zeros((h, w), dtype=bool)
    need = int(frac * w)
    placed = 0
    guard = 0
    while placed < need and guard < 200:
        guard += 1
        j = rng.integers(0, max(1, w - width))
        if not m[:, j:j + width].all():
            m[:, j:j + width] = True
            placed = int(m[0].sum())
    return m