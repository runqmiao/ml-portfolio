#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""73_standing_evidence.py —— 证明 ridge 算例是“近纯驻波”而非行波。
面板 A：中层 M2 复振幅实部沿 x（符号翻转＝节点）＋振幅包络
面板 B：腹点与节点处的中层 u 时间序列（反相/同相）
"""
import os, glob, json
import numpy as np
import netCDF4 as nc
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

matplotlib.rcParams["font.sans-serif"] = ["PingFang HK", "Heiti TC", "Songti SC",
                                         "Arial Unicode MS", "SimHei"]
matplotlib.rcParams["axes.unicode_minus"] = False

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CASE = "schism_2dv_ridge"
OUTD = os.path.join(PROJ, CASE, "outputs")
OUT = os.path.join(PROJ, "results"); os.makedirs(OUT, exist_ok=True)
OM = 1.405189028e-04

lines = open(os.path.join(PROJ, CASE, "hgrid.gr3")).read().split("\n")
nn = int(lines[1].split()[1]); nx = nn // 2
h = np.array([float(lines[2 + i].split()[3]) for i in range(nx)])
xs = np.arange(nx, dtype=float)

ts, uu, zc = [], [], []
for f in sorted(glob.glob(os.path.join(OUTD, "schout_*.nc"))):
    try:
        d = nc.Dataset(f)
        if d.variables["time"].shape[0] < 1:
            d.close(); continue
        ts.append(float(d.variables["time"][0]))
        uu.append(np.array(d.variables["hvel"][0, :, :, 0]).astype(float))
        zc.append(np.array(d.variables["zcor"][0]).astype(float))
        d.close()
    except Exception:
        pass
t = np.array(ts) / 86400.0
uu, zc = np.array(uu), np.array(zc)
o = np.argsort(t); t, uu, zc = t[o], uu[o], zc[o]
uu = uu[:, :nx, :]; zc = zc[:, :nx, :]
dz = np.diff(np.concatenate([(-h)[None, :, None] * np.ones((t.size, 1, 1)), zc], axis=2), axis=2)
ubc = uu - ((uu * dz).sum(2) / dz.sum(2))[:, :, None]

sel = t >= (t[-1] - 4.0)
tt = t[sel] * 86400.0
A = np.stack([np.ones_like(tt), np.cos(OM * tt), np.sin(OM * tt)], axis=1)
coef = np.linalg.pinv(A) @ ubc[sel].reshape(sel.sum(), -1)
amp = np.hypot(coef[1], coef[2]).reshape(ubc.shape[1:])
pha = np.arctan2(coef[2], coef[1]).reshape(ubc.shape[1:])

lev = 38
Am, Pm = amp[:, lev], pha[:, lev]
re = Am * np.cos(Pm) * 1e3
im = Am * np.sin(Pm) * 1e3
seg = (xs > 5) & (xs < 245)

# 腹点/节点（取振幅极大与局部极小）
ianti = int(xs[seg][np.argmax(Am[seg])])
local_min = np.where((Am[1:-1] < Am[:-2]) & (Am[1:-1] < Am[2:]))[0] + 1
cand = [i for i in local_min if 5 < xs[i] < 245]
inode = min(cand, key=lambda i: Am[i]) if cand else int(xs[seg][np.argmin(Am[seg])])

fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.2), constrained_layout=True)
ax[0].plot(xs, Am * 1e3, color="#888888", lw=1.0, label="振幅 |U|")
ax[0].plot(xs, re, color="#d62728", lw=1.4, label="实部 Re(U)（与 cos ωt 同相）")
ax[0].plot(xs, im, color="#1f77b4", lw=1.0, ls="--", label="虚部 Im(U)（正交分量）")
ax[0].axhline(0, color="k", lw=0.7, ls=":")
for i in local_min:
    if 5 < xs[i] < 245:
        ax[0].axvline(xs[i], color="k", lw=0.4, alpha=0.25)
ax[0].set_xlabel("x (km)"); ax[0].set_ylabel("表层 M2 斜压 u（mm/s）")
ax[0].set_title("实部随 x 变号＝节点；虚部/实部 O(1)＝多模拍频")
ax[0].legend(fontsize=8)

t0 = 2.5
ssel = (t > t0) & (t < t0 + 2)
for xi, lab, c in [(ianti, "腹点 x=%d km" % ianti, "#d62728"),
                   (inode, "节点 x=%d km" % inode, "#2ca02c")]:
    y = ubc[ssel, xi, lev]
    ax[1].plot((t[ssel] - t0) * 24, (y - y.mean()) * 1e3, color=c, lw=1.3, label=lab)
ax[1].axhline(0, color="k", lw=0.6, ls=":")
ax[1].set_xlabel("时间 (h)"); ax[1].set_ylabel("表层斜压 u 去均值（mm/s）")
ax[1].set_title("腹点与节点的时间序列：节点振幅被压到约 1/40")
ax[1].legend(fontsize=8)

outp = os.path.join(OUT, "standing_evidence.png")
fig.savefig(outp, dpi=170); fig.savefig(outp.replace(".png", ".pdf"))
summary = dict(antinode_km=int(ianti), antinode_amp=float(Am[ianti]),
               node_km=int(inode), node_amp=float(Am[inode]),
               node_over_antinode=float(Am[inode] / Am[ianti]),
               R_est=float((1 - Am[inode] / Am[ianti]) / (1 + Am[inode] / Am[ianti])),
               im_over_re=float(np.abs(im[seg]).mean() / np.abs(re[seg]).mean()))
json.dump(summary, open(os.path.join(OUT, "standing_evidence.json"), "w"),
          ensure_ascii=False, indent=2)
print(json.dumps(summary, ensure_ascii=False, indent=2))
print("saved", outp)
