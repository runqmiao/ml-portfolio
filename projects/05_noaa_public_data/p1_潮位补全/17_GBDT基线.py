# -*- coding: utf-8 -*-
"""P1 第 17 步：表格模型对照组（AutoGluon 同族：GBDT）

为什么要做这个对照组
--------------------
深度模型在这份数据上已经和物理基线打平（README 3.3），需要一个**完全不同归纳偏置**的参照。
AutoGluon 的 TabularPredictor 主力是 LightGBM / CatBoost / XGBoost 的堆叠 + 自动特征，
用 sklearn 的 HistGradientBoosting 做同族基线，结论对 AutoGluon 同样成立（见 README 3.16）。

两条铁律（都来自真实事故）
------------------------
1. **目标站在缺口时刻的水位不得以任何形式进入特征**。ESSD 2025 的 Ieodo 站重建研究里，
   XGBoost/RF/LightGBM/CatBoost 全部报出 MAE=0、R²=1，原因是它们"复用观测值"而不是预测，
   成绩是假的；同一批数据里 LSTM 的 MAE=0.018 m 才是真预测。所以这里只给缺口两端能拿到的信息。
2. **特征必须和目标同构**。第一版把"总水位的线性插值"减去"该时刻的瞬时调和"当特征，
   等于把潮汐曲率当成残差喂给模型（24 h 缺口上这一段就有 15–20 cm），连续缺口误差崩到 4.7 cm。
   正确做法是对水位和调和**各自插值后相减**，得到的才是"残差的线性插值"。

特征（逐小时，8 站共享一个模型，站点作类别特征）
  瞬时调和 | 残差线性插值 | 残差 LOCF | 到最近观测的距离 | 7 个邻站水位与其观测标记
  | 气压/风 u/v | 时刻 sin-cos | 年内 sin-cos | 站点 one-hot
目标：该时刻水位相对调和的残差（cm），只在缺口内、且原本有真值的位置上训练/评估。
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.cases import CASES, mask_for, window_starts
from src.config import DATA_PROC, SEED, STATIONS
from src.tide_pipe import L, attach_harmonic, build_arrays, load_all

CASES_USE = ("随机 5%", "连续 24h", "连续 72h", "连续 168h")
N_WIN_TRAIN = 220
H = None            # 原始单位（m）的调和预测，main 里注入


def feats(b, i0, si, others, gap, t_index, S, OBS):
    """返回 (窗口内缺口位置, 特征向量) 列表。

    插值用**整条序列**的真实观测边界（OBS[si] 为该站有观测的全局索引），
    而不是只看窗口内剩余点：否则缺口贴窗口边时会退化成单侧外推，
    把插值基线本身抬高 1 cm 左右（24 h 缺口上实测 4.21 vs 3.19）。
    """
    idx = np.arange(i0, i0 + L)
    wl = b["raw"][idx, si]
    harm = H[idx, si]
    gi = idx                               # 全局索引
    # 合成缺口点在原序列里是"有观测"的，必须先从边界集合里剔除，否则自己给自己当边界（泄漏）
    obs_i = np.setdiff1d(OBS[si], idx[gap], assume_unique=True)

    # 每个点两侧最近的**真实**观测（合成缺口不改变 OBS，故边界就是缺口两端）
    pos = np.searchsorted(obs_i, gi, side="left")
    lo = obs_i[np.clip(pos - 1, 0, len(obs_i) - 1)]
    hi = obs_i[np.clip(pos, 0, len(obs_i) - 1)]
    span = np.maximum(hi - lo, 1)
    wgt = (gi - lo) / span
    lin_wl = (1 - wgt) * b["raw"][lo, si] + wgt * b["raw"][hi, si]
    lin_h = (1 - wgt) * H[lo, si] + wgt * H[hi, si]
    r_lin = lin_wl - lin_h                  # == 残差的线性插值（插值是线性算子）
    r_locf = b["raw"][lo, si] - harm        # 左端冻结
    near = np.minimum(gi - lo, hi - gi).astype(float)

    onehot = np.zeros(S)
    onehot[si] = 1.0
    rows = []
    for j in np.flatnonzero(gap):
        r = [harm[j], r_lin[j], r_locf[j], near[j]]
        for o in others:
            r += [b["raw"][i0 + j, o], float(b["obs"][i0 + j, o] > 0.5)]
        r += [b["cov"]["pres"][i0 + j, si], b["cov"]["wu"][i0 + j, si], b["cov"]["wv"][i0 + j, si]]
        h = (t_index + j) % 24
        doy = ((t_index + j) // 24) % 365
        r += [np.sin(2 * np.pi * h / 24), np.cos(2 * np.pi * h / 24),
              np.sin(2 * np.pi * doy / 365), np.cos(2 * np.pi * doy / 365)]
        rows.append((j, np.concatenate([r, onehot])))
    return rows, wl, harm, r_lin


def main():
    global H
    d = load_all()
    d = attach_harmonic(d)
    b = build_arrays(d)
    H = d["harm"]
    tr, va, te = d["split"]
    S = len(d["sids"])
    obs_full = (d["obs"] > 0.5) & np.isfinite(d["wl"])
    OBS = [np.flatnonzero(obs_full[:, i]) for i in range(S)]

    out = []
    for case in [c for c in CASES if c[0] in CASES_USE]:
        t0 = time.time()
        rng = np.random.default_rng(SEED)
        Xtr, ytr = [], []
        for si in range(S):
            others = [s for s in range(S) if s != si]
            starts = rng.integers(0, tr.stop - tr.start - L, N_WIN_TRAIN)
            masks = mask_for(case[0], case[1], case[2], N_WIN_TRAIN, L, SEED + si)
            for wi, s0 in enumerate(starts):
                i0 = tr.start + int(s0)
                rows, wl, harm, _ = feats(b, i0, si, others, masks[wi], i0, S, OBS)
                for j, r in rows:
                    if np.isfinite(wl[j]):
                        Xtr.append(r); ytr.append((wl[j] - harm[j]) * 100)
        Xtr = np.asarray(Xtr, "float32"); ytr = np.asarray(ytr, "float32")

        m = HistGradientBoostingRegressor(max_iter=400, learning_rate=.08,
                                          max_leaf_nodes=31, l2_regularization=1.0,
                                          early_stopping=False, random_state=SEED)
        m.fit(Xtr, ytr)

        Xte, yte, rle = [], [], []
        starts = window_starts(te.stop - te.start, L, L // 2)
        for si in range(S):
            others = [s for s in range(S) if s != si]
            masks = mask_for(case[0], case[1], case[2], len(starts), L, SEED + si)
            for wi, s0 in enumerate(starts):
                i0 = te.start + int(s0)
                rows, wl, harm, r_lin = feats(b, i0, si, others, masks[wi], 0, S, OBS)
                for j, r in rows:
                    if np.isfinite(wl[j]):
                        Xte.append(r); yte.append((wl[j] - harm[j]) * 100)
                        rle.append(r[1] * 100 if np.isfinite(r[1]) else np.nan)
        Xte = np.asarray(Xte, "float32"); yte = np.asarray(yte, "float32")
        rle = np.asarray(rle, "float32")
        pred = m.predict(Xte)

        out.append({"考卷": case[0], "训练样本": len(ytr), "测试样本": len(yte),
                    "GBDT_MAE_cm": round(float(np.abs(pred - yte).mean()), 3),
                    "残差插值_MAE_cm": round(float(np.nanmean(np.abs(rle - yte))), 3),
                    "耗时s": round(time.time() - t0)})
        print(f"  {case[0]:8s} 训练{len(ytr):>7d} 测试{len(yte):>6d} "
              f"GBDT {out[-1]['GBDT_MAE_cm']:.3f} | 残差插值 {out[-1]['残差插值_MAE_cm']:.3f} cm",
              flush=True)

    df = pd.DataFrame(out)
    df.to_csv(DATA_PROC / "p1_GBDT基线.csv", index=False, encoding="utf-8-sig")
    print("\n【表格模型基线（AutoGluon 同族）】预测对象：相对调和的残差")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()