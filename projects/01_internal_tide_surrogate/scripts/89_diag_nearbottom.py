# -*- coding: utf-8 -*-
"""89_diag_nearbottom.py —— 近底代理量诊断：剪切、Ri、底应力

注意：本算例为静力层流（常值扩散系数），以下均为"分辨尺度代理量"，
不是真实湍流耗散率。输出 results/nearbottom_diag.png/.pdf 与 npz。

用法：python 89_diag_nearbottom.py <算例> <角频率> [天数窗口]
"""
import os, sys, glob
import numpy as np
import netCDF4 as nc
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["PingFang HK", "Heiti TC", "Songti SC", "Arial Unicode MS", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

CASE = sys.argv[1]; OM = float(sys.argv[2]); WIN = float(sys.argv[3]) if len(sys.argv) > 3 else 5.0
HERE = os.path.dirname(os.path.abspath(__file__)); PROJ = os.path.dirname(HERE)
CD = os.path.join(PROJ, CASE); OUTD = os.path.join(CD, "outputs")
RES = os.path.join(PROJ, "results")
CD_DRAG = 0.0025

L = open(os.path.join(CD, "hgrid.gr3")).read().split("\n")
ne, nn = map(int, L[1].split()); nx = nn // 2
h = np.array([float(L[2+i].split()[3]) for i in range(nx)])
_lon = np.array([float(L[2+i].split()[1]) for i in range(nx)])
_lat = np.array([float(L[2+i].split()[2]) for i in range(nx)])
_dlon = np.diff(_lon) * np.pi / 180 * np.cos(np.radians(0.5*(_lat[1:]+_lat[:-1]))) * 6371.0
_dlat = np.diff(_lat) * np.pi / 180 * 6371.0
xs = np.concatenate([[0], np.cumsum(np.hypot(_dlon, _dlat))])

# 层结：从 ts.ic 取单一剖面算各深度上的 N²
tl = open(os.path.join(CD, "ts.ic")).read().split("\n")
nv = int(tl[0]); zz = np.array([float(tl[1+k].split()[1]) for k in range(nv)])
TT = np.array([float(tl[1+k].split()[2]) for k in range(nv)])
rho = 1027.0 - 0.2 * (TT - 4.0)
N2prof = np.maximum(-9.81 / 1027.0 * np.gradient(rho, zz), 1e-9)

ts, uu, zc, ele = [], [], [], []
for f in sorted(glob.glob(os.path.join(OUTD, "schout_*.nc"))):
    try:
        d = nc.Dataset(f)
        if d.variables["time"].shape[0] < 1: d.close(); continue
        ts.append(float(d.variables["time"][0]))
        uu.append(np.array(d.variables["hvel"][0, :, :, 0]).astype(float)[:nx])
        zc.append(np.array(d.variables["zcor"][0]).astype(float)[:nx])
        ele.append(np.array(d.variables["elev"][0]).astype(float)[:nx])
        d.close()
    except Exception: pass
t = np.array(ts) / 86400.0
uu, zc, ele = np.array(uu), np.array(zc), np.array(ele)
o = np.argsort(t); t, uu, zc, ele = t[o], uu[o], zc[o], ele[o]
sel = t >= (t[-1] - WIN)

u0 = uu[sel, :, 0]; u1 = uu[sel, :, 1]
dz01 = zc[sel, :, 1] - zc[sel, :, 0]
shear = np.abs(u0 - u1) / np.maximum(dz01, 1e-6)

# 底层的 N²：把剖面插值到各列底层深度
zb = -h[None, :] + 0.5 * (zc[sel, :, 0] - (-h)[None, :])   # 底层中心深度
Nb2 = np.array([[np.interp(zb[i, j], zz, N2prof) for j in range(nx)] for i in range(zb.shape[0])])
Ri = Nb2 / np.maximum(shear ** 2, 1e-12)

tau = CD_DRAG * np.abs(u0) * u0
f200 = np.mean(Ri < 0.25, axis=0)
sh_max = np.nanpercentile(shear, 99, axis=0)
tau_max = np.nanmax(np.abs(tau), axis=0)

np.savez(os.path.join(RES, "nearbottom_%s.npz" % CASE), x_km=xs, H=h,
         shear_max=sh_max, Ri_med=np.nanmedian(Ri, axis=0), f_Ri025=f200,
         tau_max=tau_max, u_bot_med=np.nanmedian(np.abs(u0), axis=0))

fig, ax = plt.subplots(4, 1, figsize=(11.5, 11), sharex=True)
ax[0].fill_between(xs, 0, h, color="0.88", lw=0)
ax[0].plot(xs, h, "k-", lw=1.1); ax[0].invert_yaxis()
ax[0].set_ylabel("水深 (m)"); ax[0].set_title("%s 近底代理量（末 %g 天）" % (CASE, WIN), fontsize=13)

ax[1].plot(xs, sh_max, "C3-", lw=1.3, label="底层剪切 |du/dz| (99 分位)")
ax[1].set_ylabel("剪切 (s$^{-1}$)"); ax[1].legend(loc="upper right", fontsize=9.5)
ax[1].set_yscale("log")

ax[2].plot(xs, np.nanmedian(Ri, axis=0), "C0-", lw=1.3, label="Ri 中位")
ax[2].axhline(0.25, color="C0", ls="--", lw=0.9)
ax[2].plot(xs, f200 * 0.25, "C2-", lw=1.2, label="Ri<0.25 的时间占比（右轴）")
ax[2].set_ylabel("Ri"); ax[2].legend(loc="upper right", fontsize=9.5)
ax[2].set_yscale("log")

ax[3].plot(xs, tau_max, "C4-", lw=1.3, label="底应力峰值 Cd|u|u")
ax[3].set_ylabel("底应力 (N/m$^2$)"); ax[3].set_xlabel("断面距离 (km)")
ax[3].legend(loc="upper right", fontsize=9.5)

for a in ax[1:]:
    a.axvspan(260, 300, color="C5", alpha=0.10, lw=0)
plt.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(RES, "nearbottom_diag." + ext), dpi=160, bbox_inches="tight")

m = (xs > 40) & (xs < 520)
print("剪切中位(内部) %.2e / 最大 %.2e" % (np.median(sh_max[m]), np.nanmax(sh_max[m])))
print("Ri 中位 %.2f，Ri<0.25 占比中位 %.1f%%" % (np.nanmedian(np.nanmedian(Ri, axis=0)[m]), 100*np.nanmedian(f200[m])))
print("底应力中位 %.2e N/m2，峰值 %.2e" % (np.median(tau_max[m]), np.nanmax(tau_max[m])))
print("热点段 260-300: 剪切 %.2e, 底应力 %.2e" % (np.nanmedian(sh_max[(xs>=260)&(xs<=300)],), np.nanmedian(tau_max[(xs>=260)&(xs<=300)])))
