# -*- coding: utf-8 -*-
"""101_plot_sections.py —— 多断面几何与流场对照。

上一行：各断面水深剖面（按相对位置对齐）；下两行：同相位时刻的 |u| 场。
用法：101_plot_sections.py <tag...>   （tag = schout 前缀去掉 schism_2dv_ 也行，直接给 npz 名）
"""
import os, sys, numpy as np
import matplotlib.pyplot as plt
from matplotlib import rcParams
from matplotlib.colors import LogNorm

rcParams["font.sans-serif"] = ["PingFang HK", "Heiti TC", "Songti SC", "Arial Unicode MS", "SimHei"]
rcParams["axes.unicode_minus"] = False

HERE = os.path.dirname(os.path.abspath(__file__)); PROJ = os.path.dirname(HERE)
R = os.path.join(PROJ, "results")
tags = sys.argv[1:] or ["schism_2dv_r06gz", "schism_2dv_nw8", "schism_2dv_r05", "schism_2dv_jmnw3"]

fig = plt.figure(figsize=(10.5, 7.2))
gs = fig.add_gridspec(3, len(tags), height_ratios=[1.0, 1.35, 0.35], hspace=0.32, wspace=0.22)

ax0 = fig.add_subplot(gs[0, :])
cmap = plt.get_cmap("tab10")
for k, tg in enumerate(tags):
    d = np.load(os.path.join(PROJ, "data/ml", tg + ".npz"))
    x, Hd = d["x_km"], d["H"]
    ax0.plot(x / x[-1], -Hd, lw=1.6, color=cmap(k), label="%s（%.0f km, %.0f–%.0f m）"
             % (tg.replace("schism_2dv_", ""), x[-1], Hd.min(), Hd.max()))
ax0.set_xlabel(""); ax0.set_ylabel("水深 / m"); ax0.set_ylim(-4200, 0)
ax0.legend(fontsize=7.5, ncol=2, loc="lower left"); ax0.grid(alpha=0.25)
ax0.set_title("断面几何", fontsize=10)

vmax = 0
fields = []
for tg in tags:
    d = np.load(os.path.join(PROJ, "data/ml", tg + ".npz"))
    T = d["u"].shape[0]
    i = int(0.85 * T)
    zz = d["z"][i] - d["elev"][i][:, None]          # 相对水面深度（正=向下）
    uu = d["u"][i].copy()
    fields.append((d["x_km"], zz, uu, tg, d["t"][i], np.percentile(np.abs(uu), 99) + 1e-9, d["H"]))

DGRID = np.linspace(np.floor(min(f[1].min() for f in fields) / 100.0) * 100.0, 0.0, 241)

for k, (x, zz, uu, tg, tt, vp, Hd_bed) in enumerate(fields):
    ax = fig.add_subplot(gs[1, k])
    # 61 个 σ 层强拉伸（表层 0.01 m、底层 135 m），直接 pcolormesh 会出现白色竖条伪影。
    # 先逐列插值到均匀深度网格再画，色块才连续。
    dgrid = DGRID          # 统一深度网格，避免浅水断面下方留白被误读成缺测
    Zu = np.full((x.size, dgrid.size), np.nan)
    for j in range(x.size):
        Zj, Uj = zz[j], uu[j]
        ok = np.argsort(Zj)
        Zu[j] = np.interp(dgrid, Zj[ok], Uj[ok] / vp, left=np.nan, right=np.nan)
        Zu[j, dgrid < -Hd_bed[j]] = np.nan                   # 海底以下不画（dgrid 为负深度）
    # 表层薄层层间跳变是数值噪声，显示时做 5 点（≈80 m）垂向滑动平均，只影响出图不影响指标
    from scipy.ndimage import uniform_filter1d
    Zsm = uniform_filter1d(np.nan_to_num(Zu, nan=0.0), size=5, axis=1)
    Zsm[np.isnan(Zu)] = np.nan
    Zu = Zsm
    X2, D2 = np.meshgrid(x, dgrid)
    _cm = plt.get_cmap("RdBu_r").copy(); _cm.set_bad("0.82")   # 海底以下用浅灰，免得和 0 值同色
    m = ax.pcolormesh(X2, D2, Zu.T, cmap=_cm, shading="auto", vmin=-0.5, vmax=0.5)
    ax.plot(x, Hd_bed, color="0.35", lw=0.8)
    ax.set_ylim(-4000, 0)
    ax.set_title("%s  t=%.1f d" % (tg.replace("schism_2dv_", ""), tt), fontsize=8.5)
    ax.text(0.02, 0.02, "|u|$_{99}$=%.2f m/s" % vp, transform=ax.transAxes, fontsize=7,
            color="0.15", va="bottom")
    ax.set_xlabel("x / km", fontsize=8); ax.tick_params(labelsize=7)
    if k == 0:
        ax.set_ylabel("深度 / m", fontsize=8)

cax = fig.add_subplot(gs[2, :])
cb = fig.colorbar(m, cax=cax, orientation="horizontal")
cb.set_label("u / |u|$_{99}$（各断面自身归一，出图含 80 m 垂向平滑；灰色=海底以下，非缺测）", fontsize=8); cb.ax.tick_params(labelsize=7)

fig.savefig(os.path.join(R, "sections_cases.png"), dpi=170, bbox_inches="tight")
fig.savefig(os.path.join(R, "sections_cases.pdf"), bbox_inches="tight")
print("→ results/sections_cases.png")
