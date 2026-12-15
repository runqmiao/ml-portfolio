#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""72_plot_phase_structure.py —— 对比三套算例的复振幅结构（实部/虚部），
回答“为什么相位斜率≈0”：若虚部（与 cos 正交的分量）全段≈0，
说明斜压场与正压强迫瞬时同相，是局地受迫响应而非辐射行波。
"""
import os, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

matplotlib.rcParams["font.sans-serif"] = ["PingFang HK", "Heiti TC", "Songti SC",
                                         "Arial Unicode MS", "SimHei"]
matplotlib.rcParams["axes.unicode_minus"] = False

HERE = os.path.dirname(os.path.abspath(__file__)); PROJ = os.path.dirname(HERE)
PHYS = os.path.join(PROJ, "synthetic", "physics")
OUT = os.path.join(PROJ, "results"); os.makedirs(OUT, exist_ok=True)

CASES = [("schism_2dv_openbc2", "连续陆坡·行波边界·有海绵", "#1f77b4"),
         ("schism_2dv_openbc3", "连续陆坡·行波边界·无海绵", "#d62728"),
         ("schism_2dv_ridge",   "局部山脊·行波边界·有海绵", "#2ca02c")]

fig, ax = plt.subplots(1, 3, figsize=(15.5, 4.4), constrained_layout=True)
res = {}

for case, lab, c in CASES:
    p = os.path.join(PHYS, "harmonics_%s.npz" % case)
    if not os.path.exists(p):
        continue
    d = np.load(p)
    x, a, ph = d["x_km"], d["amp_u2"], d["pha_u2"]
    lev = 20
    A, P = a[:, lev], ph[:, lev]
    re = A * np.cos(np.deg2rad(P)) * 1e3
    im = A * np.sin(np.deg2rad(P)) * 1e3
    ax[0].plot(x, re, color=c, lw=1.4, label=lab + "（实部）")
    ax[0].plot(x, im, color=c, lw=1.0, ls="--", alpha=0.75, label=lab + "（虚部）")
    ax[1].plot(x, A * 1e3, color=c, lw=1.2, label=lab)
    ax[2].scatter(x[::3], np.degrees(np.unwrap(np.deg2rad(P[::3]))), s=10, color=c, alpha=0.7)

    seg = (x > 10) & (x < 240); As = A[seg]; g = As > As.max() * 0.5
    co = np.polyfit(x[seg][g], np.deg2rad(P[seg][g]), 1)
    res[case] = dict(slope_deg_per_km=float(np.degrees(co[0])),
                     span_200km=float(np.degrees(co[0] * 200)),
                     re_max=float(np.abs(re).max()), im_max=float(np.abs(im).max()),
                     im_over_re=float(np.abs(im).mean() / np.abs(re).mean()))

ax[0].axhline(0, color="k", lw=0.6, ls=":")
ax[0].set_xlabel("x (km)"); ax[0].set_ylabel("中层 M2 斜压 u（×10⁻³ m/s）")
ax[0].set_title("复振幅：实部（实线）与虚部（虚线）")
ax[0].legend(fontsize=8, ncol=1)

ax[1].set_xlabel("x (km)"); ax[1].set_ylabel("中层 M2 振幅（×10⁻³ m/s）")
ax[1].set_title("M2 振幅包络（中层）")
ax[1].legend(fontsize=8)

ax[2].set_xlabel("x (km)"); ax[2].set_ylabel("M2 相位（°，已解缠）")
ax[2].set_title("M2 相位沿程（每 3 km 抽样）")

OUTP = os.path.join(OUT, "phase_structure.png")
fig.savefig(OUTP, dpi=170); fig.savefig(OUTP.replace(".png", ".pdf"))
json.dump(res, open(os.path.join(OUT, "phase_structure.json"), "w"),
          ensure_ascii=False, indent=2)
print(json.dumps(res, ensure_ascii=False, indent=2))
print("saved", OUTP)
