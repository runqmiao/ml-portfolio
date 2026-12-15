# -*- coding: utf-8 -*-
"""109_plot_new_sections.py —— 第二批 4 条新断面的斜压速度场（同一潮相位）。

用途：确认新算例的场是"物理上说得通"的——深断面以低频斜压模态为主、
浅陆架断面在坡折处出现强剪切、长断面出现多模态叠加。若某个断面画出来是噪声，
说明该算例不能进训练集。

输出：results/new_sections_field.png（BATCH=2）/ results/new_sections3.png（BATCH=3）
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import rcParams

rcParams["font.sans-serif"] = ["PingFang HK", "Heiti TC", "Songti SC", "Arial Unicode MS", "SimHei"]
rcParams["axes.unicode_minus"] = False

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(HERE)
ML = os.path.join(PROJ, "data", "ml")
R = os.path.join(PROJ, "results")

BATCH = os.environ.get("BATCH", "2")
if BATCH == "3":
    CASES = [("schism_2dv_r03", "R03 · 677 km · 86–3404 m（0.55×）"),
             ("schism_2dv_r07", "R07 · 409 km · 51–3519 m（0.55×）"),
             ("schism_2dv_l8", "L8 · 315 km · 410–4096 m（1.64×）"),
             ("schism_2dv_l9", "L9 · 334 km · 365–3922 m（0.88×）")]
    SUFFIX = "new_sections3"
else:
    CASES = [("schism_2dv_r02", "R02 · 1003 km · 138–4057 m"),
             ("schism_2dv_r01", "R01 · 943 km · 1539–3818 m"),
             ("schism_2dv_r08", "R08 · 335 km · 40–3025 m"),
             ("schism_2dv_l13", "L13 · 521 km · 55–4003 m")]
    SUFFIX = "new_sections_field"

fig, axs = plt.subplots(2, 2, figsize=(11.6, 7.4))
for ax, (case, title) in zip(axs.ravel(), CASES):
    d = np.load(os.path.join(ML, case + ".npz"))
    u, z, elev, x, t = d["u"], d["z"], d["elev"], d["x_km"], d["t"]
    i = int(np.argmin(np.abs(t - 7.5)))
    zz = z[i] - elev[i][:, None]                      # 相对水面深度（负值）
    vm = np.percentile(np.abs(u[i]), 99)
    lv = np.linspace(-vm, vm, 41)
    X2 = np.tile(x[:, None], (1, zz.shape[1]))
    cf = ax.contourf(X2, zz, u[i], levels=lv, cmap="RdBu_r", extend="both")
    ax.fill_between(x, zz[:, 0], zz.min() - 200, color="0.35", zorder=3)
    ax.plot(x, -d["H"], color="k", lw=0.7, zorder=4)
    ax.set_ylim(-4200, 0)
    ax.set_xlim(0, x[-1])
    ax.set_title("%s\n$|u|_{99}$ = %.2f m/s" % (title, vm), fontsize=9)
    ax.set_xlabel("断面距离 / km"); ax.set_ylabel("深度 / m")
    fig.colorbar(cf, ax=ax, shrink=0.85, label="斜压速度 / (m s$^{-1}$)")

fig.suptitle(("第三批" if BATCH == "3" else "第二批") + "断面的斜压速度场（t = 7.5 d，各断面按自身 99 分位配色）", fontsize=12)
fig.tight_layout()
fig.savefig(os.path.join(R, SUFFIX + ".png"), dpi=160, bbox_inches="tight")
fig.savefig(os.path.join(R, SUFFIX + ".pdf"), bbox_inches="tight")
print("已写", os.path.join(R, SUFFIX + ".png"))
