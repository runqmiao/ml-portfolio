# -*- coding: utf-8 -*-
"""87_geometry_check.py —— 2DV 网格水平压缩的定量对照

对比三条：真实 R06 断面（543.3 km）、旧 2DV 网格（250.2 km）、新 2DV 网格（543.3 km）。
输出 results/geometry_check.png/.pdf
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["PingFang HK", "Heiti TC", "Songti SC", "Arial Unicode MS", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

HERE = os.path.dirname(os.path.abspath(__file__)); PROJ = os.path.dirname(HERE)
RES = os.path.join(PROJ, "results")
OM_M2 = 1.405189028e-4; F = 5.11e-5


def read_grid(path):
    L = open(path).read().split("\n")
    nn = int(L[1].split()[1])
    n = nn // 2
    lon = np.array([float(L[2 + i].split()[1]) for i in range(n)])
    lat = np.array([float(L[2 + i].split()[2]) for i in range(n)])
    H = np.array([float(L[2 + i].split()[3]) for i in range(n)])
    R = 6371.0
    dlon = np.diff(lon) * np.pi / 180 * np.cos(np.radians(0.5 * (lat[1:] + lat[:-1]))) * R
    dlat = np.diff(lat) * np.pi / 180 * R
    x = np.concatenate([[0], np.cumsum(np.hypot(dlon[:n - 1], dlat[:n - 1]))])
    return x, H, lon, lat


def smooth(v, w):
    if w < 2:
        return v
    k = np.ones(w) / w; pad = w // 2
    return np.convolve(np.pad(v, pad, mode="edge"), k, mode="valid")[:v.size]


def smooth_len(v, dx_km, L_km=11.0):
    """按物理长度（默认 11 km）做滑动平均，三条曲线口径一致"""
    return smooth(v, max(1, int(round(L_km / dx_km))))


d = np.load(os.path.join(PROJ, "data", "real", "R06_results.npz"), allow_pickle=True)
XR, HR = d["X_km"], d["H_profile"]
N2, ZD = d["N2_interpolated_values"], d["new_depth"]
dx_real = float(np.median(np.diff(XR)))
Nb = smooth_len(np.maximum(np.array([np.interp(HR[i], ZD, N2[:, i]) for i in range(XR.size)]), 2 * OM_M2 ** 2), dx_real)
s_real = np.sqrt(np.maximum(OM_M2 ** 2 - F ** 2, 1e-12) / np.maximum(Nb - OM_M2 ** 2, 1e-12))
slope_real = np.abs(smooth_len(np.gradient(HR, XR * 1000.0), dx_real))
g_real = slope_real / s_real

x_old, H_old, _, _ = read_grid(os.path.join(PROJ, "schism_2dv_r06z", "hgrid.gr3"))
x_new, H_new, lon_new, lat_new = read_grid(os.path.join(PROJ, "schism_2dv_r06gz", "hgrid.gr3"))
sl_old = np.abs(smooth_len(np.gradient(H_old, np.median(np.diff(x_old)) * 1000.0), np.median(np.diff(x_old)),
                           L_km=11.0 * x_old[-1] / XR[-1]))
sl_new = np.abs(smooth_len(np.gradient(H_new, np.median(np.diff(x_new)) * 1000.0), np.median(np.diff(x_new)),
                           L_km=11.0 * x_new[-1] / XR[-1]))

dx_old = np.median(np.diff(x_old)); dx_new = np.median(np.diff(x_new))
g_old_at_real = np.interp(XR, x_old, sl_old) / s_real
g_new_at_real = np.interp(XR, x_new, sl_new) / s_real

fig, ax = plt.subplots(2, 1, figsize=(11.5, 7.4), sharex=True)

ax[0].fill_between(XR, 0, HR, color="0.88", lw=0)
ax[0].plot(XR, HR, "k-", lw=1.8, label="真实 R06 断面（543.3 km，点距 0.53 km）")
ax[0].plot(x_old, H_old, "C3-", lw=1.8, label="旧 2DV 网格（250.2 km，列距 1.00 km）")
ax[0].plot(x_new, H_new, "C0--", lw=1.6, label="新 2DV 网格（543.3 km，列距 2.12 km）")
ax[0].invert_yaxis(); ax[0].set_ylabel("水深 (m)", fontsize=11)
ax[0].legend(loc="lower left", fontsize=10)
ax[0].set_title("同一套深度序列，铺在不同水平尺度上：旧网格把 543 km 压成 250 km", fontsize=13)
ax[0].annotate("", xy=(250, 3776), xytext=(543, 3776),
               arrowprops=dict(arrowstyle="<->", color="0.35", lw=1.2))
ax[0].text(396, 3520, "被压掉的 293 km", ha="center", fontsize=10, color="0.3")

ax[1].plot(XR[1:], slope_real[1:], "k-", lw=1.6, label="真实断面坡度（11 km 平滑）")
ax[1].plot(x_old[1:], sl_old[1:], "C3-", lw=1.4,
           label="旧网格坡度（同口径，中位放大 %.2f 倍）" % (np.median(sl_old) / np.median(slope_real[1:])))
ax[1].plot(x_new[1:], sl_new[1:], "C0--", lw=1.3, label="新网格坡度（中位 %.3f）" % np.median(sl_new))
ax[1].axhline(0.03, color="0.4", ls=":", lw=1)
ax[1].text(430, 0.033, "M2 特征线斜率 s ≈ 0.03", fontsize=9.5, color="0.35")
ax[1].axvspan(260, 300, color="C4", alpha=0.10, lw=0)
ax[1].text(278, 0.235, "γ 热点段\n260–300 km", ha="center", fontsize=9.5, color="#6c3483")
ax[1].set_ylabel("底坡 |dh/dx|", fontsize=11)
ax[1].set_xlabel("断面距离 (km)", fontsize=11)
ax[1].legend(loc="upper right", fontsize=10)
ax[1].set_ylim(0, 0.27)

plt.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(RES, "geometry_check." + ext), dpi=165, bbox_inches="tight")

print("真实坡度中位 %.4f；旧网格中位 %.4f（放大 %.2f 倍）；新网格中位 %.4f"
      % (np.median(slope_real[1:]), np.median(sl_old),
         np.median(sl_old) / np.median(slope_real[1:]), np.median(sl_new)))
