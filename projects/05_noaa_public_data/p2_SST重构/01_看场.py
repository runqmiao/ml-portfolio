# -*- coding: utf-8 -*-
"""P2 第 1 步：把海温场画出来，先确认"数据没读反"。

图里「空间域：统一经纬度方向与范围」和「报告图不可省」这两条，
说的其实是同一件事 —— 一张三联图（真值/输入/重建）比十行指标更能证明你做对了。
前提是你自己的底图方向是对的，所以先画原始场。
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.config import DATA_PROC, FIG

from src.plotting import setup as setup_plot
setup_plot()


def main():
    d = np.load(DATA_PROC / "sst_scs.npz", allow_pickle=True)
    sst, lat, lon, ocean, t = d["sst"], d["lat"], d["lon"], d["ocean"], d["time"]
    print("形状", sst.shape, "海洋格点", int(ocean.sum()), "/", ocean.size)

    # 季节对比：冬 / 夏各取一天
    i_w, i_s = 15, min(len(t) - 1, 200)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4), dpi=170)
    vmin, vmax = np.nanpercentile(sst[:, ocean], [1, 99])
    for ax, i, tag in zip(axes, [i_w, i_s], ["冬季", "夏季"]):
        f = np.where(ocean, sst[i], np.nan)
        im = ax.pcolormesh(lon, lat, f, cmap="RdYlBu_r", vmin=vmin, vmax=vmax)
        ax.set_aspect("equal")
        ax.set_title(f"{tag} {str(t[i])[:10]}")
        ax.set_xlabel("经度 (°E)"); ax.set_ylabel("纬度 (°N)")
    fig.colorbar(im, ax=axes, label="SST (°C)", shrink=.85)
    fig.suptitle("南海北部海温（OISST v2.1, 0.25°）", fontsize=12)
    fig.savefig(FIG / "p2_海温季节对比.png", bbox_inches="tight")

    # 陆地掩膜检查
    fig, ax = plt.subplots(figsize=(5.6, 4.6), dpi=170)
    ax.pcolormesh(lon, lat, ocean.astype(float), cmap="Blues", shading="auto")
    ax.set_aspect("equal"); ax.set_title("海洋格点掩膜（深色=海洋）")
    ax.set_xlabel("经度 (°E)"); ax.set_ylabel("纬度 (°N)")
    fig.tight_layout()
    fig.savefig(FIG / "p2_陆地掩膜.png")
    print("图已输出到", FIG)


if __name__ == "__main__":
    main()