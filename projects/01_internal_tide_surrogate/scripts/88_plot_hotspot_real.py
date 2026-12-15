# -*- coding: utf-8 -*-
"""88_plot_hotspot_real.py —— 真实几何算例与真实 γ 的对照图

panel 1: 真实断面地形 + γ(M2/K1)
panel 2: 贴底二次/一次谐波比（各算例）
panel 3: 贴底一次振幅

用法：python 88_plot_hotspot_real.py [算例列表...]
输出：results/hotspot_compare_real.png/.pdf
"""
import os, sys, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["PingFang HK", "Heiti TC", "Songti SC", "Arial Unicode MS", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

HERE = os.path.dirname(os.path.abspath(__file__)); PROJ = os.path.dirname(HERE)
RES = os.path.join(PROJ, "results")
OM_M2 = 1.405189028e-4; F = 5.11e-5


def smooth_len(v, dx_km, L_km=11.0):
    w = max(1, int(round(L_km / dx_km)))
    if w < 2:
        return v
    k = np.ones(w) / w; pad = w // 2
    return np.convolve(np.pad(v, pad, mode="edge"), k, mode="valid")[:v.size]


d = np.load(os.path.join(PROJ, "data", "real", "R06_results.npz"), allow_pickle=True)
XR, HR = d["X_km"], d["H_profile"]
N2, ZD = d["N2_interpolated_values"], d["new_depth"]
dx = float(np.median(np.diff(XR)))
Nb = smooth_len(np.maximum(np.array([np.interp(HR[i], ZD, N2[:, i]) for i in range(XR.size)]), 2 * OM_M2 ** 2), dx)
s = np.sqrt(np.maximum(OM_M2 ** 2 - F ** 2, 1e-12) / np.maximum(Nb - OM_M2 ** 2, 1e-12))
g = np.abs(smooth_len(np.gradient(HR, XR * 1000.0), dx)) / s

CASES = sys.argv[1:] or ["schism_2dv_r06gz"]
COLORS = ["#c0392b", "#1f77b4", "#2ca02c", "#8e44ad", "#e67e22"]
LABEL = {"schism_2dv_r06gz": "M2 61 层（真实几何）",
         "schism_2dv_r06gz_k1amp": "K1 同振幅 61 层（真实几何）",
         "schism_2dv_r06z": "M2 61 层（旧压缩几何）",
         "schism_2dv_r06": "M2 40 层（旧压缩几何）",
         "schism_2dv_r06_k1amp": "K1 同振幅（旧压缩几何）"}

fig, ax = plt.subplots(3, 1, figsize=(12, 9.6), sharex=True)
ax[0].fill_between(XR, 0, HR, color="0.88", lw=0)
ax[0].plot(XR, HR, "k-", lw=1.2)
ax[0].invert_yaxis(); ax[0].set_ylabel("水深 (m)")
ax[0].set_title("真实 R06 断面与临界坡度参数 γ（γ=|坡度|/特征线斜率）", fontsize=13)
a2 = ax[0].twinx()
a2.plot(XR, g, "C3-", lw=1.3, label="γ (M2)")
a2.axhline(1.0, color="C3", ls="--", lw=0.8)
a2.axhspan(0.8, 1.2, color="C3", alpha=0.12, lw=0)
a2.set_ylabel("γ (M2)", color="C3"); a2.set_ylim(0, 2.0); a2.legend(loc="upper left")

for i, c in enumerate(CASES):
    f = os.path.join(RES, "harm_%s.npz" % c)
    if not os.path.exists(f):
        print("缺少", f); continue
    z = np.load(f)
    lab = LABEL.get(c, c)
    ax[1].plot(z["x_km"], z["ratio"], color=COLORS[i % 5], lw=1.4, label=lab)
    ax[2].plot(z["x_km"], z["a1_nb"], color=COLORS[i % 5], lw=1.4, label=lab)
    k = int(np.argmax(z["ratio"]))
    print("%-24s 峰值 %.3f @%.0f km (H=%.0f m)  中位 %.3f" %
          (lab, z["ratio"][k], z["x_km"][k], z["H"][k], np.nanmedian(z["ratio"])))

for a in ax[1:]:
    a.axvspan(260, 300, color="C4", alpha=0.10, lw=0)
ax[1].set_ylabel("贴底 二次/一次 谐波振幅比")
ax[1].legend(loc="upper right", fontsize=9.5, ncol=2)
ax[1].set_ylim(0, 0.12)
ax[2].set_ylabel("贴底一次谐波振幅 (m/s)")
ax[2].set_xlabel("断面距离 (km)")
ax[2].legend(loc="upper right", fontsize=9.5, ncol=2)
ax[0].set_xlim(0, 543)
ax[1].text(278, 0.108, "γ 热点段 260–300 km", ha="center", fontsize=9.5, color="#6c3483")

plt.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(RES, "hotspot_compare_real." + ext), dpi=165, bbox_inches="tight")
print("saved results/hotspot_compare_real.png")
