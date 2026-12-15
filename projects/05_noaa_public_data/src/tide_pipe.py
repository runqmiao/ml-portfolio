# -*- coding: utf-8 -*-
"""P1 的公共管道：读表 -> 选站 -> 切分 -> 归一化 -> 造带缺口的样本。

所有脚本共用这一份，保证"基线"和"神经网络"看到的是**同一批缺口、同一批真值**。
这一点比模型结构重要：如果基线和模型各自挖洞，指标就没法放在一张表里比。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import DATA_RAW, STATIONS
from src.splits import TrainScaler, time_split
from src.tide_data import tidy

L = 240          # 窗口长度：10 天。最长考卷是「连续断 7 天」，两头还要各留 1.5 天上下文，
                 # 否则 168h 连续缺口会把整个窗口吃干，模型和基线都无从下手
MIN_COVER = 0.90  # 训练段覆盖率低于这个的站直接不用


def load_panel():
    p = DATA_RAW / "panel.pkl"
    if not p.exists():
        from src.tide_data import build_panel
        build_panel().to_pickle(p)
    return pd.read_pickle(p)


def load_all(min_cover: float = MIN_COVER):
    panel = load_panel()
    sids, wl, flag, bad, cov = tidy(panel)
    tr, va, te = time_split(len(wl))

    # 官方判为可疑的点，对补全任务而言也不可信 —— 一律当缺测
    obs = np.isfinite(wl) & ~bad

    keep = []
    for i, s in enumerate(sids):
        c = obs[tr, i].mean()
        if c >= min_cover:
            keep.append(i)
        else:
            print(f"  跳过 {STATIONS[s][0]}：训练段覆盖率 {c:.1%} < {min_cover:.0%}")
    sids = [sids[i] for i in keep]
    wl, flag, bad, obs = wl[:, keep], flag[:, keep], bad[:, keep], obs[:, keep]
    cov = {k: v[:, keep] for k, v in cov.items()}

    return dict(panel=panel, sids=sids, wl=wl, flag=flag, bad=bad, obs=obs,
                cov=cov, split=(tr, va, te))


def build_arrays(d, idx_slice=None):
    """返回可直接进模型的归一化张量 + 掩码。"""
    tr, va, te = d["split"]
    wl, obs = d["wl"], d["obs"]
    if idx_slice is not None:
        wl, obs = wl[idx_slice], obs[idx_slice]
        cov = {k: v[idx_slice] for k, v in d["cov"].items()}
        flags = d["flag"][idx_slice]
    else:
        cov = d["cov"]
        flags = d["flag"]

    # 归一化统计量只从训练段取（图里第 4 条坑位）
    tr_wl = d["wl"][tr]
    sc_wl = TrainScaler(np.where(d["obs"][tr], d["wl"][tr], np.nan), slice(None))

    z = (wl - sc_wl.mu) / sc_wl.sd
    z = np.where(obs, z, 0.0).astype("float32")

    zc = {}
    for k, v in cov.items():
        # 逐站统计：关岛和夏威夷的气压量级接近，但风场差异大，混在一起算会掩盖局地变化
        mu = np.nanmean(v[tr], axis=0)
        sd = np.nanstd(v[tr], axis=0)
        sd = np.where(sd > 1e-6, sd, 1.0)
        zz = (v - mu) / sd
        zc[k] = (np.where(np.isfinite(v), zz, 0.0)).astype("float32")

    out = dict(z=z, obs=obs.astype("float32"), cov=zc, flag=flags,
               scaler=sc_wl, raw=wl)
    if "sp" in d:
        sp = d["sp"]
        if idx_slice is not None:
            sp = sp[idx_slice]
        # 逐站标准化（空间场量纲差异大：风 m/s、气压梯度 Pa/m、旋度 N/m³）
        mu = np.nanmean(sp[tr], axis=0)
        sd = np.nanstd(sp[tr], axis=0)
        sd = np.where(sd > 1e-12, sd, 1.0)
        out["sp"] = ((sp - mu) / sd).astype("float32")
    if "basin" in d:
        bs = d["basin"]
        if idx_slice is not None:
            bs = bs[idx_slice]
        # 大尺度通道各站共用（同一份 Kwajalein/ONI），所以按通道全局标准化，
        # 不能像 sp 那样逐站（逐站会把同一条曲线按 8 个站标准化成 8 条不同曲线）
        mu = np.nanmean(bs[tr], axis=0)
        sd = np.nanstd(bs[tr], axis=0)
        sd = np.where(sd > 1e-12, sd, 1.0)
        zz = (bs - mu) / sd
        # 低通在序列两端会留 NaN（39h 窗口），不填掉会顺 loss 变成 NaN —— 第一次训练就是这么废的
        out["basin"] = np.where(np.isfinite(zz), zz, 0.0).astype("float32")
    if "harm" in d:
        # 调和预测用同一个 scaler 归一化，保证与 z 同尺度
        out["zh"] = ((d["harm"][idx_slice] - sc_wl.mu) / sc_wl.sd).astype("float32") \
            if idx_slice is not None else ((d["harm"] - sc_wl.mu) / sc_wl.sd).astype("float32")
    return out


def time_enc(n, t0):
    """时间编码：日周期 + 年周期。潮位强锁相于这两个尺度，不给编码等于让网络自己数。"""
    h = (np.arange(n) + t0) % 24
    doy = ((np.arange(n) + t0) // 24) % 365
    return np.stack([np.sin(2 * np.pi * h / 24), np.cos(2 * np.pi * h / 24),
                     np.sin(2 * np.pi * doy / 365), np.cos(2 * np.pi * doy / 365)],
                    axis=1).astype("float32")


def attach_harmonic(d):
    """用训练段的观测标定调和常数，再外推到全时段。

    这一步是整个 P1 的物理先验：潮汐本身是可解析预报的（误差 ~cm 级），
    神经网络真正要学的是「调和预测之外的那部分」——风暴增水、季节变化、仪器漂移。
    把调和预测直接作为输入通道，等价于让模型从"从零拟合一条正弦"变成"修正一个物理解"。
    """
    from src import baselines as B
    tr = d["split"][0]
    wl, obs = d["wl"], d["obs"]
    t = np.arange(len(wl), dtype="float64")
    H = np.zeros_like(wl, dtype="float64")
    for i in range(wl.shape[1]):
        y = wl[:, i]
        m = obs[:, i] & np.isfinite(y)
        m[tr.stop:] = False           # 只用训练段（含近一年之外的早期数据）
        coef = B.harmonic_coef(t, y, m)
        H[:, i] = B.harmonic_apply(coef, t) if coef is not None else 0.0
    d["harm"] = H.astype("float32")
    return d


def attach_spatial(d):
    """挂上 NCEP 空间场（T,S,K），没有缓存就现场构建。"""
    from src import ncep
    arr, names = ncep.build(n_hours=len(d["wl"]))
    d["sp"] = arr
    d["sp_names"] = names
    return d


def attach_basin(d):
    """挂上大尺度海平面代理（Kwajalein / Wake 亚潮余水位 + ONI）。"""
    from src import basin
    arr, names = basin.build(n_hours=len(d["wl"]))
    d["basin"] = arr
    d["basin_names"] = names
    return d


def make_x(bundle, i0, i1, target, other, use_harm: bool = True, use_sp: bool = False,
           use_basin: bool = False):
    """拼一个窗口的输入张量 (T, C)。

    use_harm / use_sp 是显式开关，而不是"看 bundle 里有没有"：
    评估时要同时加载带调和与不带调和的模型，靠 bundle 猜会串味。
    """
    z, obs, cov = bundle["z"], bundle["obs"], bundle["cov"]
    chans = [z[i0:i1, target:target + 1], obs[i0:i1, target:target + 1]]
    if use_harm and "zh" in bundle:        # 调和预测（物理先验）
        chans.append(bundle["zh"][i0:i1, target:target + 1])
    chans.append(z[i0:i1, other])
    chans.append(obs[i0:i1, other])
    # 协变量只喂**目标站自己**的。曾经把 8 个站的协变量全拼进来（通道数 69），
    # 结果 "单站" 模式下模型照样能偷看别的站的气压，单站/多站的对比就废了。
    for k in ("pres", "wu", "wv"):
        if k in cov:
            chans.append(cov[k][i0:i1, target:target + 1])
    for k in ("pres", "wu", "wv"):
        if k in cov:
            chans.append(np.isfinite(cov[k][i0:i1, target:target + 1]).astype("float32"))
    if use_sp and "sp" in bundle:
        chans.append(bundle["sp"][i0:i1, target])        # (T, K) 空间场
    if use_basin and "basin" in bundle:
        chans.append(bundle["basin"][i0:i1])             # (T, K) 大尺度代理，各站共用
    chans.append(time_enc(i1 - i0, i0))
    return np.concatenate(chans, axis=1)


N_CH = None


def n_channels(bundle):
    global N_CH
    if N_CH is None:
        x = make_x(bundle, 0, 8, 0, list(range(1, min(3, len(bundle["sids"])))))
        N_CH = x.shape[1]
    return N_CH