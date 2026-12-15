# -*- coding: utf-8 -*-
"""P1 第 1 步：数据体检。

图里「项目：每个项目都要有基线」之前其实还差一步 —— **数据集要能自证可用**。
面试官第一个问题往往是"你的数据有没有断、断了多少"，这张表就是答案。
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.config import DATA_RAW, FIG, STATIONS
from src.tide_data import build_panel, tidy

from src.plotting import setup as setup_plot
setup_plot()


def main():
    panel = build_panel()
    panel.to_pickle(DATA_RAW / "panel.pkl")
    sids, wl, flag, bad, cov = tidy(panel)
    names = [STATIONS[s][0] for s in sids]

    # ---------- 覆盖率表 ----------
    obs = np.isfinite(wl) & ~bad
    rows = []
    for i, s in enumerate(sids):
        rows.append({
            "站": names[i], "站号": s,
            "缺测率": f"{1-obs[:, i].mean():.2%}",
            "官方可疑点": int(bad[:, i].sum()),
            "最长连续缺口(h)": int(_longest_run(~obs[:, i])),
            "均值(m)": round(float(np.nanmean(wl[:, i])), 3),
            "标准差(m)": round(float(np.nanstd(wl[:, i])), 3),
        })
    tab = pd.DataFrame(rows)
    tab.to_csv(ROOT / "data" / "processed" / "站网体检.csv", index=False)
    print(tab.to_string(index=False))

    # ---------- 图1：站网分布 ----------
    # 经度统一按 0~360 画（夏威夷 = 200° 左右，关岛 = 144.7°），
    # 否则 -160° 和 +145° 会被甩到图的两端，看起来像两个不相干的海区。
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), dpi=170,
                             gridspec_kw={"width_ratios": [1.35, 1]})
    ax = axes[0]
    for i, s in enumerate(sids):
        _, la, lo = STATIONS[s]
        ax.scatter(lo % 360, la, s=70, c="#1f6feb", zorder=3)
        # 全尺度图上不逐站标注（6 个站挤在 4° 内必然重叠），只标两个站群，
        # 站点细节交给右侧放大图

    ax.annotate("夏威夷群岛 6 站", (201, 22.3), fontsize=9, color="#333")
    ax.annotate("关岛 2 站", (145.5, 13.0), fontsize=9, color="#333")
    ax.set_xlim(125, 215); ax.set_ylim(11.5, 24)
    ax.set_xlabel("经度 (°E，0–360 约定)")
    ax.set_ylabel("纬度 (°N)")
    ax.set_title("(a) 太平洋尺度：夏威夷群岛 + 关岛", fontsize=10)
    ax.set_xticks([140, 150, 160, 200, 210],
                  ["140°E", "150°E", "160°E", "200°E\n(=160°W)", "210°E"])
    ax.grid(alpha=.25)

    ax = axes[1]
    for i, s in enumerate(sids):
        _, la, lo = STATIONS[s]
        if lo > 0:
            continue
        ax.scatter(lo, la, s=70, c="#1f6feb", zorder=3)
        ax.annotate(names[i], (lo, la), textcoords="offset points",
                    xytext=(6, 6 if i % 2 == 0 else -12), fontsize=8)
    ax.set_xlim(-160.5, -154.5); ax.set_ylim(19.2, 22.4)
    ax.set_xlabel("经度 (°E)"); ax.set_ylabel("纬度 (°N)")
    ax.set_title("(b) 夏威夷群岛放大（6 站）", fontsize=10)
    ax.grid(alpha=.25)
    fig.tight_layout()
    fig.savefig(FIG / "p1_站网分布.png")

    # ---------- 图2：逐年缺测率热力图 ----------
    years = sorted(set(panel.index.year))
    mat = np.full((len(sids), len(years)), np.nan)
    for j, y in enumerate(years):
        sel = panel.index.year == y
        mat[:, j] = 1 - obs[sel].mean(axis=0)
    fig, ax = plt.subplots(figsize=(8.2, 3.6), dpi=160)
    im = ax.imshow(mat * 100, aspect="auto", cmap="YlOrRd", vmin=0, vmax=30)
    ax.set_xticks(range(len(years)), years, rotation=45, fontsize=7)
    ax.set_yticks(range(len(sids)), names, fontsize=8)
    for j in range(len(years)):
        for i in range(len(sids)):
            if np.isfinite(mat[i, j]) and mat[i, j] > 0.01:
                ax.text(j, i, f"{mat[i,j]*100:.0f}", ha="center", va="center", fontsize=6,
                        color="white" if mat[i, j] > .15 else "black")
    fig.colorbar(im, ax=ax, label="缺测率 (%)")
    ax.set_title("逐年缺测率（含官方质控剔除）")
    fig.tight_layout()
    fig.savefig(FIG / "p1_逐年缺测率.png")

    # ---------- 图3：一段真实缺口 ----------
    # 第一版取的是第 0 个站（Nawiliwili）的前 60 天，而那站缺测率 0.00%，
    # 图画出来干干净净、一个红点都没有，"缺口示例"四个字挂空了。
    # 改成自动挑缺口最长的站，并定位到最长连续缺口那一段。
    gaps = []
    for i in range(len(sids)):
        miss = ~obs[:, i]
        d = np.diff(np.r_[0, miss.astype(int), 0])
        st, en = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
        if len(st):
            k = int(np.argmax(en - st))
            gaps.append((i, int(st[k]), int(en[k]), int(en[k] - st[k])))
    i, g0, g1, glen = max(gaps, key=lambda r: r[3])
    pad = 24 * 20
    a, b = max(0, g0 - pad), min(len(panel), g1 + pad)
    seg = slice(a, b)
    t = panel.index[seg]
    fig, ax = plt.subplots(figsize=(9.4, 3.2), dpi=160)
    y = wl[seg, i]
    ax.plot(t, y, lw=.9, c="#333", label="水位")
    bad_t = ~obs[seg, i]
    ax.scatter(t[bad_t], np.full(bad_t.sum(), np.nanmin(y) - .08), s=6, c="#e63946",
               label=f"缺测/可疑（最长连续 {glen} h ≈ {glen/24:.0f} 天）")
    ax.set_ylabel("水位 (m, MSL)")
    ax.set_title(f"{names[i]}：最长连续缺口（{str(t[0])[:10]} 起）")
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(alpha=.2)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(FIG / "p1_真实缺口示例.png")
    print("图已输出到", FIG)


def _longest_run(mask: np.ndarray) -> int:
    best = cur = 0
    for v in mask:
        cur = cur + 1 if v else 0
        best = max(best, cur)
    return best


if __name__ == "__main__":
    main()