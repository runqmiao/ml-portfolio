#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""143_compare_celt_py.py —— Python 版 CELT（Nm=2）与 SCHISM 对比。"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.sans-serif"] = ["Arial Unicode MS", "Heiti TC", "PingFang SC", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(PROJ, "results")
os.makedirs(RES, exist_ok=True)

cel = np.load("/tmp/celt_py_r09_nm2.npz")
sch = np.load(os.path.join(PROJ, "data", "ml", "schism_2dv_r09.npz"))

# CELT：x=0 深端 3536 → 浅端 79；z_out 正值向下
xc = cel["X_km"]; Hc = cel["H_profile"]; zc = cel["z_out"]
uc = cel["u"]; uAc = cel["uA"]; uBc = cel["uB"]
# SCHISM：x 递增 0→202，0 是深端；u(T,nx,nz)
xs = sch["x_km"]; Hs = sch["H"]; zs = sch["z"].ravel(); us = sch["u"]

print("CELT  x %.1f→%.1f km  H %.0f→%.0f  u %s" % (xc[0], xc[-1], Hc[0], Hc[-1], uc.shape))
print("SCHISM x %.1f→%.1f km  H %.0f→%.0f  u %s" % (xs[0], xs[-1], Hs[0], Hs[-1], us.shape))


def m2_amp(u, x, z, H, nx=200):
    """沿 x 的 M2 振幅：先按 x 分箱，取每箱内 |u| 的 99 分位。"""
    edges = np.linspace(x.min(), x.max(), nx + 1)
    xm = 0.5 * (edges[1:] + edges[:-1])
    amp = np.full(nx, np.nan)
    idx = np.clip(np.digitize(x, edges) - 1, 0, nx - 1)
    for k in range(nx):
        sel = idx == k
        if sel.any():
            amp[k] = np.nanpercentile(np.abs(u[sel]), 99)
    return xm, amp


xm_c, amp_c = m2_amp(np.abs(uc), xc, zc, Hc)
us_t = us.transpose(1, 2, 0)   # (nx, nz, T)
xm_s, amp_s = m2_amp(np.abs(us_t), xs, zs, Hs)
_, amp_cA = m2_amp(np.abs(uAc), xc, zc, Hc)
_, amp_cB = m2_amp(np.abs(uBc), xc, zc, Hc)

ok = np.isfinite(amp_c) & np.isfinite(amp_s) & (Hs[:len(amp_s)] >= 0)
seg = [(0, 50), (50, 100), (100, 150), (150, 202)]
cases = []
for a, b in seg:
    mc = np.nanmean(amp_c[(xm_c >= a) & (xm_c < b)])
    ms = np.nanmean(amp_s[(xm_s >= a) & (xm_s < b)])
    cases.append((a, b, mc, ms, ms / mc if mc > 0 else np.nan))

fig = plt.figure(figsize=(13, 9))
gs = fig.add_gridspec(3, 2, height_ratios=[1, 1, 1.1], hspace=0.38, wspace=0.25)

ax = fig.add_subplot(gs[0, :])
ax.plot(xs, -Hs, "k-", lw=1.6, label="地形")
ax.set_ylabel("深度 (m)"); ax.invert_yaxis(); ax.legend(loc="lower left")
ax.set_title("R09 断面：Python CELT（Nm=2）vs SCHISM", fontsize=12)
ax.grid(alpha=.3)

ax = fig.add_subplot(gs[1, :])
ax.plot(xm_s, amp_s, "b-", lw=1.8, label="SCHISM |u|$_{M2}$")
ax.plot(xm_c, amp_c, "r--", lw=1.8, label="CELT 整体（uA+uB）")
ax.plot(xm_c, amp_cB, "g:", lw=1.4, label="CELT 入射 uB")
ax.plot(xm_c, amp_cA, "m:", lw=1.4, label="CELT 反射 uA")
ax.set_ylabel("|u| (m/s)"); ax.set_xlabel("x (km)")
ax.legend(ncol=4, fontsize=9); ax.grid(alpha=.3)

ax = fig.add_subplot(gs[2, 0])
w = 12
xs_ = np.arange(len(cases))
ax.bar(xs_ - w/2, [c[2] for c in cases], w, label="CELT", color="r", alpha=.75)
ax.bar(xs_ + w/2, [c[3] for c in cases], w, label="SCHISM", color="b", alpha=.75)
ax.set_xticks(xs_); ax.set_xticklabels(["%d\n%d" % (c[0], c[1]) for c in cases], fontsize=8)
ax.set_xlabel("分段 (km)"); ax.set_ylabel("|u| 分段均值 (m/s)"); ax.legend(fontsize=9); ax.grid(alpha=.3, axis="y")

ax = fig.add_subplot(gs[2, 1])
r = [c[4] for c in cases]
ax.set_ylim(0, 45)
ax.bar(xs_, r, color=["#d62728" if v > 1.5 or v < 0.67 else "#2ca02c" for v in r], alpha=.85)
ax.axhline(1, color="k", ls="--", lw=1)
for i, v in enumerate(r):
    ax.text(i, min(v + 0.8, 38), "%.2f" % v, ha="center", fontsize=10, fontweight="bold")
ax.set_xticks(xs_); ax.set_xticklabels(["%d\n%d" % (c[0], c[1]) for c in cases], fontsize=8)
ax.set_xlabel("分段 (km)"); ax.set_ylabel("SCHISM / CELT"); ax.grid(alpha=.3, axis="y")

fig.savefig(os.path.join(RES, "r09_celtpy_vs_schism.png"), dpi=140, bbox_inches="tight")
print("已写 results/r09_celtpy_vs_schism.png")
for c in cases:
    print("  %3d-%3d km  CELT %.3f  SCHISM %.3f  比 %.2f" % c)
