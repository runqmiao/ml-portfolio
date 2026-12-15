#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""75_plot_modes.py —— 模态分解结果图：mode-1/mode-2 振幅与 mode-1 相位沿 x。"""
import os, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

matplotlib.rcParams["font.sans-serif"] = ["PingFang HK", "Heiti TC", "Songti SC",
                                         "Arial Unicode MS", "SimHei"]
matplotlib.rcParams["axes.unicode_minus"] = False

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(PROJ, "results")
CASES = [("schism_2dv_ridge", "局部山脊（有海绵）"),
         ("schism_2dv_openbc3", "连续陆坡（无海绵）")]

fig, axs = plt.subplots(1, 2, figsize=(13, 4.3), constrained_layout=True)
for ax, (case, title) in zip(axs, CASES):
    d = json.load(open(os.path.join(OUT, "modal_decomp_%s.json" % case)))
    x = np.array(d["x_km"])
    a1 = np.array(d["modes"]["m1"]["amp"])
    a2 = np.array(d["modes"]["m2"]["amp"])
    p1 = np.array(d["modes"]["m1"]["phase_deg"])
    e1 = d["modes"]["m1"]["energy_frac"] * 100
    e2 = d["modes"]["m2"]["energy_frac"] * 100
    nr = d["modes"]["m1"]["node_ratio"]
    R = (1 - nr) / (1 + nr)
    c1 = float(np.median(d["C2"]))
    ax.plot(x, a1 / a1.max(), color="#d62728", lw=1.5, label="mode-1 振幅（归一）")
    ax.plot(x, a2 / a1.max(), color="#1f77b4", lw=1.2, ls="--", label="mode-2 振幅")
    ax.set_xlabel("x (km)"); ax.set_ylabel("模态振幅（相对 mode-1 峰值）")
    ax.set_title("%s\nmode-1 能量 %.0f%%、mode-2 %.0f%%；节点/腹点 %.2f → R≈%.2f"
                 % (title, e1, e2, nr, R), fontsize=10)
    ax.grid(alpha=0.25)
    ax2 = ax.twinx()
    ax2.scatter(x, p1, s=8, color="#2ca02c", alpha=0.75, label="mode-1 相位")
    ax2.set_ylabel("mode-1 相位（°）", color="#2ca02c")
    ax2.tick_params(axis="y", colors="#2ca02c")
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=8, loc="upper right")

outp = os.path.join(OUT, "modal_decomp.png")
fig.savefig(outp, dpi=170); fig.savefig(outp.replace(".png", ".pdf"))
print("saved", outp)
for case, _ in CASES:
    d = json.load(open(os.path.join(OUT, "modal_decomp_%s.json" % case)))
    c1 = float(np.median(d["C2"])); lam = 2 * np.pi / (np.sqrt(1.405189028e-04 ** 2 - 5.0e-5 ** 2) / c1) / 1e3
    print("%s: c1=%.2f m/s, λ1=%.0f km, mode-1 能量 %.0f%%" %
          (case, c1, lam, 100 * d["modes"]["m1"]["energy_frac"]))
