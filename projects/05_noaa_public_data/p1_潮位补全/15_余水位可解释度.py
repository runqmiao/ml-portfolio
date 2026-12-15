# -*- coding: utf-8 -*-
"""P1 第 15 步：余水位里，本地气象到底能解释多少？

「信息不足」这句话必须量化，否则就是空话。把水位拆开看：
    观测 = 调和（可解析） + 余水位（天气驱动） + 噪声
余水位近似为 观测 − 调和。然后问：**用本站气压、气压变化率、风，线性模型能解释余水位多少方差？**
这个 R² 就是「本地气象信息量」的一个下界估计。

一个必须处理的细节：残差里还留着没扣干净的潮汐。直接算自相关会看到
1 h 高 → 12 h 低 → 24 h 又高 的怪现象，那是 M2（12.42 h）周期在作怪，不是「增水可预测」。
所以主结果用**亚潮信号**：39 小时滑动平均（够压掉 M2/S2/K1），
剩下的才是风暴增水、季节变化这些真正需要预测的东西。

两个问题要分开答：
1. 同一时刻的解释度 —— 补长缺口时，水位没有观测了，但气象还在，它能提供多少信息；
2. 随步长衰减的解释度 —— 光靠连续性还能带你走多远。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.config import DATA_PROC, FIG, STATIONS
from src.plotting import setup
from src.tide_pipe import attach_harmonic, build_arrays, load_all

WIN = 39                     # 亚潮低通窗口（小时）
HOR = [3, 6, 12, 24, 48, 72]


def lagged(a, k):
    out = np.full_like(a, np.nan, dtype="float64")
    if k == 0:
        return a.astype("float64")
    out[k:] = a[:-k]
    return out


def lowpass(a, w=WIN):
    """中心滑动平均，nan 不污染（按有效点计数归一）。"""
    v = np.isfinite(a).astype("float64")
    x = np.where(np.isfinite(a), a, 0.0)
    ker = np.ones(w)
    num = np.convolve(x, ker, mode="same")
    den = np.convolve(v, ker, mode="same")
    out = np.where(den > w * 0.5, num / np.maximum(den, 1), np.nan)
    out[:w] = np.nan
    out[-w:] = np.nan
    return out


def design(cov, i):
    """5 个气象特征：气压 25h 均值、气压 6h 变化、u/v 的 25h 均值、风速 25h 均值。"""
    p = lowpass(cov["pres"][:, i].astype("float64"), 25)
    dp = p - lagged(p, 6)
    u = lowpass(cov["wu"][:, i].astype("float64"), 25)
    v = lowpass(cov["wv"][:, i].astype("float64"), 25)
    s = lowpass(np.hypot(cov["wu"][:, i], cov["wv"][:, i]).astype("float64"), 25)
    return np.column_stack([p, dp, u, v, s])


def fit_r2(X, y, tr, te):
    """最小二乘；返回 (训练 R², 测试 R²)。"""
    out = []
    for sl in (tr, te):
        m = np.isfinite(y) & np.all(np.isfinite(X), axis=1)
        mask = np.zeros(len(y), bool)
        mask[sl.start:sl.stop] = True
        m &= mask
        if m.sum() < 2000:
            out.append(np.nan); continue
        A = np.column_stack([np.ones(m.sum()), X[m]])
        yy = y[m]
        beta, *_ = np.linalg.lstsq(A, yy, rcond=None)
        pred = A @ beta
        out.append(1 - float(((yy - pred) ** 2).sum()) / max(float(((yy - yy.mean()) ** 2).sum()), 1e-12))
    return out[0], out[1]


def r2_h(X, r, tr, te, h):
    y = np.full_like(r, np.nan)
    y[:-h] = r[h:] if h > 0 else r
    return fit_r2(X, y, tr, te)[1]


def main():
    d = load_all()
    d = attach_harmonic(d)
    b = build_arrays(d)
    tr, va, te = d["split"]
    raw, harm, obs = b["raw"], d["harm"], d["obs"]

    rows, hrows = [], []
    for i, sid in enumerate(d["sids"]):
        r = np.where(obs[:, i], raw[:, i] - harm[:, i], np.nan)
        rs = lowpass(r, WIN)                      # 亚潮余水位
        X = design(b["cov"], i)

        _, r2_raw = fit_r2(X, r, tr, te)
        _, r2_sub = fit_r2(X, rs, tr, te)
        Xself = np.column_stack([lagged(rs, 1), lagged(rs, 3), lagged(rs, 6)])
        d_self = {h: r2_h(Xself, rs, tr, te, h) for h in HOR}
        d_met = {h: r2_h(X, rs, tr, te, h) for h in HOR}

        rows.append({"站": STATIONS[sid][0],
                     "余水位σ_cm": np.nanstd(r[tr]) * 100,
                     "亚潮σ_cm": np.nanstd(rs[tr]) * 100,
                     "R2_气象→余水位": r2_raw,
                     "R2_气象→亚潮": r2_sub})
        hrows.append({"站": STATIONS[sid][0],
                      **{f"连续性_{h}h": d_self[h] for h in HOR},
                      **{f"气象_{h}h": d_met[h] for h in HOR}})
        print(f"  {STATIONS[sid][0]:12s} σ={np.nanstd(rs[tr])*100:5.1f}cm  "
              f"气象→亚潮 R²={r2_sub:.3f}  " +
              " ".join(f"{h}h:{d_self[h]:.2f}/{d_met[h]:.2f}" for h in (6, 24, 72)), flush=True)

    df = pd.DataFrame(rows).round(3)
    hdf = pd.DataFrame(hrows).round(3)
    df.to_csv(DATA_PROC / "p1_余水位可解释度.csv", index=False, encoding="utf-8-sig")
    hdf.to_csv(DATA_PROC / "p1_余水位_步长衰减.csv", index=False, encoding="utf-8-sig")

    print("\n【同一时刻的解释度】")
    print(df.to_string(index=False))
    print(f"  平均：本地气象解释余水位 {df['R2_气象→余水位'].mean():.3f}，"
          f"解释亚潮余水位 {df['R2_气象→亚潮'].mean():.3f}")
    print("\n【随步长衰减】8 站平均 R²（连续性 / 本地气象）")
    for h in HOR:
        print(f"  {h:>3d} h：连续性 {hdf[f'连续性_{h}h'].mean():.3f}   气象 {hdf[f'气象_{h}h'].mean():.3f}")
    _fig(df, hdf)


def _fig(df, hdf):
    import matplotlib.pyplot as plt
    setup()
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.2), gridspec_kw={"width_ratios": [1.1, 1]})
    ax = axes[0]
    x = np.arange(len(df))
    ax.bar(x - .2, df["R2_气象→余水位"], .4, color="#8ecae6", label="对原始余水位")
    ax.bar(x + .2, df["R2_气象→亚潮"], .4, color="#023047", label="对亚潮余水位（39h 低通）")
    ax.set_xticks(x); ax.set_xticklabels(df["站"], rotation=25, fontsize=8)
    ax.set_ylabel("测试段 R²"); ax.set_ylim(0, .45); ax.grid(alpha=.2, axis="y")
    ax.set_title("本地气压 + 风只解释得了一成多", fontsize=10.5)
    ax.legend(fontsize=8)

    ax = axes[1]
    ax.plot(HOR, [hdf[f"连续性_{h}h"].mean() for h in HOR], "o-", c="#fb8500", label="连续性（自身前 6 h）")
    ax.plot(HOR, [hdf[f"气象_{h}h"].mean() for h in HOR], "s-", c="#023047", label="本地气压 + 风")
    ax.axhline(0, c="#999", lw=.8)
    ax.set_xticks(HOR); ax.set_xticklabels([str(h) for h in HOR], fontsize=8)
    ax.set_xlabel("预测步长 h（小时）"); ax.set_ylabel("测试段 R²")
    ax.set_title("亚潮余水位：越往后越只能靠连续性", fontsize=10.5)
    ax.grid(alpha=.25); ax.legend(fontsize=8)
    fig.tight_layout()
    p = FIG / "p1_余水位可解释度.png"; fig.savefig(p, dpi=170); plt.close(fig)
    print("已输出", p)


if __name__ == "__main__":
    main()