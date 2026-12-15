# -*- coding: utf-8 -*-
"""CELT 真实断面速度场：结构 + 近底振幅 + 与 γ 热点对照。"""
import os, json
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["PingFang HK", "Heiti TC", "Songti SC", "Arial Unicode MS", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False
PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(PROJ, "results")

d = np.load(os.path.join(PROJ, "data", "real", "R06_results.npz"), allow_pickle=True)
X = d["X_km"]; H = d["H_profile"]; Z = d["new_depth"]
UM = np.empty((X.size, Z.size))
U = d["u"]
UM = np.abs(np.asarray(U, dtype=complex)).astype(float)   # (x, z)
# 陆地/水外掩膜
for i in range(X.size):
    UM[i, Z > H[i]] = np.nan

Hgrid = np.tile(H[:, None], (1, Z.size))
depth_below_sfc = Z[None, :]
hgt_above_bed = Hgrid - depth_below_sfc

def band_mean(lo, hi):
    m = (hgt_above_bed >= lo) & (hgt_above_bed <= hi)
    with np.errstate(all="ignore"):
        return np.nanmax(np.where(m, UM, np.nan), axis=1)

u_nb = band_mean(5, 60)        # 近底 5–60 m
u_mid = band_mean(200, 400)
u_sfc = band_mean(0, 40)

crit = json.load(open(os.path.join(RES, "criticality.json")))

fig = plt.figure(figsize=(12, 8))
ax = fig.add_subplot(2, 1, 1)
pc = ax.pcolormesh(X, Z, np.log10(np.where(UM > 1e-5, UM, np.nan)).T, cmap="viridis", shading="auto")
ax.plot(X, H, "w-", lw=1.2)
ax.set_ylim(0, 1200); ax.invert_yaxis()
ax.set_ylabel("深度 (m)"); ax.set_title("CELT 真实断面 mode-1 水平流速幅值 |u|（m/s）")
cb = fig.colorbar(pc, ax=ax, pad=0.01); cb.set_label("log10|u|")

ax2 = fig.add_subplot(2, 1, 2)
ax2.plot(X, u_sfc, label="表层 0–40 m")
ax2.plot(X, u_mid, label="中层 200–400 m")
ax2.plot(X, u_nb, label="近底 5–60 m", lw=1.6)
for xa, xb in [(260, 300)]:
    ax2.axvspan(xa, xb, color="C3", alpha=0.15, lw=0, label="γ 热点 260–300 km")
ax2.set_xlabel("断面距离 (km)"); ax2.set_ylabel("|u| 幅值 (m/s)")
ax2.legend(loc="upper right", ncol=2); ax2.grid(alpha=0.3)
ax2.set_title("沿断面各深度带的流速幅值")

plt.tight_layout()
for ext in ("png", "pdf"):
    plt.savefig(os.path.join(RES, "celt_velocity_real_section." + ext), dpi=160, bbox_inches="tight")

mask = ~np.isnan(u_nb)
print("近底 |u| max %.3f @ %.0f km；中层 max %.3f；表层 max %.3f" % (
    np.nanmax(u_nb), X[np.nanargmax(u_nb)], np.nanmax(u_mid), np.nanmax(u_sfc)))
print("热点段(260-300 km) 近底均值 %.4f，全断面均值 %.4f" % (
    np.nanmean(u_nb[(X >= 260) & (X <= 300)]), np.nanmean(u_nb)))
np.savez(os.path.join(RES, "celt_velocity_profiles.npz"), x_km=X, u_sfc=u_sfc, u_mid=u_mid, u_nb=u_nb)
print("saved results/celt_velocity_real_section.png")
