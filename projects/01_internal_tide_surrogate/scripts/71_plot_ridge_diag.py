#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""71_plot_ridge_diag.py —— 山脊算例：地形、振幅包络与相位斜率

判断“局部源能否产生传播性内潮”：
  相位斜率 > 0.5 deg/km（200 km 跨度 >100°）才算明显传播。
"""
from __future__ import annotations
import os, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.sans-serif"] = ["PingFang HK", "Heiti TC", "Songti SC", "Arial Unicode MS", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PHY = os.path.join(HERE, "synthetic", "physics")
RES = os.path.join(HERE, "results")

d = np.load(os.path.join(PHY, "harmonics_schism_2dv_ridge.npz"))
x, H, a2, p2 = d["x_km"], d["H"], d["amp_u2"], d["pha_u2"]

fig, ax = plt.subplots(1, 3, figsize=(13.5, 3.9))
ax[0].fill_between(x, -H, 0, color="#c9d6df")
ax[0].set_title("地形：2400 m 平底 + 局部山脊"); ax[0].set_xlabel("x (km)"); ax[0].set_ylabel("z (m)")

for lev, lab, c in [(38, "表层", "#3b7dd8"), (20, "中层", "#d1495b"), (2, "近底", "#2a9d8f")]:
    A = a2[:, lev]
    ax[1].plot(x, A / A.max(), color=c, lw=1.2, label=lab)
    seg = (x > 10) & (x < 240)
    As = A[seg]
    good = As > As.max() * 0.5
    xg, ph = x[seg][good], np.degrees(np.unwrap(np.deg2rad(p2[seg, lev][good])))
    if len(xg) > 4:
        coef = np.polyfit(xg, np.deg2rad(ph), 1)
        slope = np.degrees(coef[0])
        ax[2].plot(xg, ph, "o", ms=2.5, color=c, alpha=.5)
        ax[2].plot(xg, np.degrees(np.polyval(coef, xg)), color=c, lw=1.6,
                   label="%s：%.2f°/km" % (lab, slope))
ax[1].set_title("M2 振幅包络（归一化）"); ax[1].set_xlabel("x (km)"); ax[1].legend(fontsize=9)
ax[2].set_title("M2 相位沿程（高振幅点）"); ax[2].set_xlabel("x (km)"); ax[2].legend(fontsize=9)
ax[2].axhline(0, color="k", lw=.5, ls=":")
for a in ax: a.grid(alpha=.3)
plt.tight_layout()
png = os.path.join(RES, "ridge_diag.png")
plt.savefig(png, dpi=160)

out = {}
for lev, lab in [(38, "surface"), (20, "middle"), (2, "bottom")]:
    A = a2[:, lev]; seg = (x > 10) & (x < 240); As = A[seg]; good = As > As.max() * 0.5
    if good.sum() > 4:
        coef = np.polyfit(x[seg][good], np.deg2rad(np.unwrap(np.deg2rad(p2[seg, lev][good]))), 1)
        out[lab] = {"slope_deg_per_km": float(np.degrees(coef[0])),
                    "span_200km": float(np.degrees(coef[0]) * 200),
                    "amp_max": float(A.max())}
json.dump(out, open(os.path.join(RES, "ridge_diag.json"), "w"), indent=1)
print(json.dumps(out, indent=1)); print("saved", png)
