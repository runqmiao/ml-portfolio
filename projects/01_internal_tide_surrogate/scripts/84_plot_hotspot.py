# -*- coding: utf-8 -*-
"""84_plot_hotspot.py —— 非线性热点三图对照：γ、二次谐波、近底一次振幅。"""
import os, numpy as np, matplotlib.pyplot as plt
plt.rcParams["font.sans-serif"] = ["PingFang HK", "Heiti TC", "Songti SC", "Arial Unicode MS", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False
PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); RES = os.path.join(PROJ, "results")
OM, F = 1.405189028e-4, 5.11e-5

d = np.load(os.path.join(PROJ, "data", "real", "R06_results.npz"), allow_pickle=True)
XS, HS, N2S, ZS = d["X_km"], d["H_profile"], d["N2_interpolated_values"], d["new_depth"]
x = np.linspace(XS[0], XS[-1], 251); H = np.interp(x, XS, HS)
Nb = np.array([np.interp(H[i], ZS, [np.interp(x[i], XS, N2S[k]) for k in range(ZS.size)]) for i in range(251)])
Nb = np.maximum(Nb, 2*OM**2)
sl = np.abs(np.convolve(np.pad(np.gradient(H, x*1000), 10, mode="edge"), np.ones(21)/21, "valid"))[:251]
s = np.sqrt((OM**2-F**2)/np.maximum(Nb-OM**2, 1e-12))
g = sl/s

cases = [("schism_2dv_r06", "M2 40 层", "C0"), ("schism_2dv_r06z", "M2 61 层", "C3"),
         ("schism_2dv_r06_k1", "K1 40 层", "C2")]
fig, ax = plt.subplots(3, 1, figsize=(12, 9), sharex=True)
ax[0].fill_between(x, 0, H, color="0.85", lw=0); ax[0].plot(x, H, "k-", lw=1)
ax[0].invert_yaxis(); ax[0].set_ylabel("水深 (m)"); ax[0].set_title("真实断面地形")
a0 = ax[0].twinx(); a0.plot(x, g, "C3-", lw=1.2); a0.axhline(1, color="C3", ls="--", lw=.8)
a0.axhspan(0.8, 1.2, color="C3", alpha=.12, lw=0); a0.set_ylabel("γ（M2）", color="C3")
a0.set_ylim(0, 2.2)

for c, lab, col in cases:
    h = np.load(os.path.join(RES, "harm_%s.npz" % c)); ax[1].plot(h["x_km"], h["ratio"], col, lw=1.2, label=lab)
ax[1].axvspan(260, 300, color="C3", alpha=.12, lw=0, label="γ 热点 260–300 km")
ax[1].set_ylabel("贴底 二次/一次 振幅比"); ax[1].legend(loc="upper left", ncol=2); ax[1].grid(alpha=.3)

for c, lab, col in cases:
    h = np.load(os.path.join(RES, "harm_%s.npz" % c)); ax[2].plot(h["x_km"], h["a1_nb"], col, lw=1.2, label=lab)
ax[2].set_ylabel("贴底 一次谐波振幅 (m/s)"); ax[2].set_xlabel("断面距离 (km)"); ax[2].grid(alpha=.3)
ax[2].legend(loc="upper right")
plt.tight_layout()
for e in ("png", "pdf"): plt.savefig(os.path.join(RES, "hotspot_compare."+e), dpi=160, bbox_inches="tight")

for c, lab, col in cases:
    h = np.load(os.path.join(RES, "harm_%s.npz" % c)); r = h["ratio"]; w = (h["x_km"] >= 40) & (h["x_km"] <= 500)
    k = np.argmax(np.where(w, r, 0))
    print("%-22s 峰值 %.3f @%.0f km（H %.0f m）；260–300 km 均值 %.3f；与 γ 相关 %.2f" % (
        c, r[k], h["x_km"][k], h["H"][k], r[(h["x_km"]>=260)&(h["x_km"]<=300)].mean(), np.corrcoef(g[w], r[w])[0,1]))
