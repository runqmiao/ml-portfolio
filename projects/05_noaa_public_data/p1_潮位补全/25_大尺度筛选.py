# -*- coding: utf-8 -*-
"""P1 第 25 步：大尺度海平面信号能不能补上关岛的缺口？（3.19）

3.17 的结论是"关岛两站加什么都不动"（R² 0.165），3.18 进一步证明把 NCEP 环流接进模型也没用。
所以这一轮换**变量类型**：不再找"更准的局地天气"，而是找**大尺度海面高度**。

判据事先钉死（和 3.17 同一套，避免事后挑数）：
    * 主判据：关岛两站的亚潮余水位 R² 至少过 0.40（现状 0.075 / 0.114）；
    * 辅判据：8 站平均 R² 提升 ≥ 0.05。

产出：p1_大尺度筛选.csv、figures/p1_大尺度筛选.png
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.basin import build as build_basin
from src.config import DATA_PROC, FIG, STATIONS
from src.plotting import setup
from src.tide_pipe import attach_harmonic, build_arrays, load_all

WIN = 39


def _lowpass(a, w=WIN):
    v = np.isfinite(a).astype("float64")
    x = np.where(np.isfinite(a), a, 0.0)
    num = np.convolve(x, np.ones(w), mode="same")
    den = np.convolve(v, np.ones(w), mode="same")
    out = np.where(den > w * 0.5, num / np.maximum(den, 1), np.nan)
    out[:w] = np.nan
    out[-w:] = np.nan
    return out


def _load15():
    """直接复用 15 号脚本里的 design()，保证"本地气象"这一列与 3.17 的口径完全一致。"""
    spec = importlib.util.spec_from_file_location("m15", ROOT / "p1_潮位补全" / "15_余水位可解释度.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def fit_r2(X, y, te):
    m = np.isfinite(y) & np.all(np.isfinite(X), axis=1)
    mask = np.zeros(len(y), bool)
    mask[te.start:te.stop] = True
    m &= mask
    if m.sum() < 2000:
        return np.nan
    A = np.column_stack([np.ones(m.sum()), X[m]])
    yy = y[m]
    beta, *_ = np.linalg.lstsq(A, yy, rcond=None)
    p = A @ beta
    return 1 - float(((yy - p) ** 2).sum()) / max(float(((yy - yy.mean()) ** 2).sum()), 1e-12)


def main():
    m15 = _load15()
    d = load_all()
    d = attach_harmonic(d)
    b = build_arrays(d)
    tr, va, te = d["split"]

    basin, names = build_basin(len(d["wl"]))
    Xb = np.column_stack([_lowpass(basin[:, k]) for k in range(2)])   # 两个岛站，ONI 留给模型当慢变量

    rows, series = [], {}
    for i, sid in enumerate(d["sids"]):
        r = np.where(d["obs"][:, i], b["raw"][:, i] - d["harm"][:, i], np.nan)
        rs = _lowpass(r)                                  # 亚潮余水位（目标）
        Xl = m15.design(b["cov"], i)                      # 本地气压 + 风（5 个特征）
        r2_l = fit_r2(Xl, rs, te)
        r2_b = fit_r2(Xb, rs, te)
        r2_lb = fit_r2(np.column_stack([Xl, Xb]), rs, te)
        rows.append({"站": STATIONS[sid][0], "站号": sid,
                     "R2_本地": r2_l, "R2_大尺度": r2_b, "R2_本地+大尺度": r2_lb,
                     "增量": r2_lb - r2_l})
        series[STATIONS[sid][0]] = rs
        print(f"  {STATIONS[sid][0]:12s} 本地 {r2_l:.3f}  大尺度 {r2_b:.3f}  合并 {r2_lb:.3f}  "
              f"增量 {r2_lb-r2_l:+.3f}", flush=True)

    df = pd.DataFrame(rows).round(3)
    df.to_csv(DATA_PROC / "p1_大尺度筛选.csv", index=False, encoding="utf-8-sig")
    print("\n8 站平均：本地 {:.3f} → 本地+大尺度 {:.3f}（增量 {:+.3f}）".format(
        df["R2_本地"].mean(), df["R2_本地+大尺度"].mean(), df["增量"].mean()))

    # ---------- 图 ----------
    setup()
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.3), gridspec_kw={"width_ratios": [1.15, 1]})
    ax = axes[0]
    x = np.arange(len(df))
    ax.bar(x - .18, df["R2_本地"], .36, color="#bdbdbd", label="本地气压 + 风")
    ax.bar(x + .18, df["R2_本地+大尺度"], .36, color="#1d3557", label="+ Kwajalein / Wake 亚潮水位")
    ax.axhline(.40, ls="--", lw=1, c="#e63946")
    ax.text(len(df) - .5, .41, "判据 0.40", ha="right", fontsize=7.5, color="#e63946")
    for xi, (a_, b_) in enumerate(zip(df["R2_本地"], df["R2_本地+大尺度"])):
        ax.annotate(f"+{b_-a_:.2f}", (xi + .18, b_ + .008), ha="center", fontsize=6.8, color="#1d3557")
    ax.set_xticks(x)
    ax.set_xticklabels(df["站"], rotation=25, fontsize=8)
    ax.set_ylabel("测试段 R²（亚潮余水位）")
    ax.set_ylim(0, .55)
    ax.grid(alpha=.22, axis="y")
    ax.legend(fontsize=7.5, loc="upper left")
    ax.set_title("关岛：0.075/0.114 → 0.24/0.19，翻了两三倍但仍在 0.40 线下", fontsize=10)

    ax = axes[1]
    sl = slice(te.start, te.start + 24 * 120)             # 测试段前 120 天
    tt = np.arange(sl.stop - sl.start) / 24
    apra = series["Apra_Harbor"][sl] * 100
    kwa = _lowpass(basin[:, 0])[sl] * 100
    ax.plot(tt, apra, lw=1.1, c="#1d3557", label="Apra Harbor 余水位")
    ax.plot(tt, kwa, lw=1.1, c="#e07a5f", alpha=.9, label="Kwajalein 余水位（低通）")
    ax.set_xlabel("测试段天数"); ax.set_ylabel("cm")
    m = np.isfinite(apra) & np.isfinite(kwa)
    cc = np.corrcoef(apra[m], kwa[m])[0, 1]
    ax.set_title(f"同相位但振幅不等（r={cc:.2f}）：抄它会抄出误差", fontsize=10)
    ax.grid(alpha=.22); ax.legend(fontsize=7.5)
    fig.tight_layout()
    p = FIG / "p1_大尺度筛选.png"
    fig.savefig(p, dpi=170); plt.close(fig)
    print("已输出", p)


if __name__ == "__main__":
    main()