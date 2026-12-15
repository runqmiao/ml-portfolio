# -*- coding: utf-8 -*-
"""93_resonance_check.py —— 检查 2DV 算例是否存在无耗散共振增长。

输出 results/resonance_growth.png/.pdf
"""
import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import rcParams

rcParams["font.sans-serif"] = ["PingFang HK", "Heiti TC", "Songti SC", "Arial Unicode MS", "SimHei"]
rcParams["axes.unicode_minus"] = False

HERE = os.path.dirname(os.path.abspath(__file__)); PROJ = os.path.dirname(HERE)
R = os.path.join(PROJ, "results")
CASES = [("schism_2dv_r06gz", "M2", 12.4206), ("schism_2dv_r06gz_k1amp", "K1", 23.9345)]

fig, axs = plt.subplots(1, 3, figsize=(13, 3.6))
for case, lab, per in CASES:
    d = np.load(os.path.join(PROJ, "data", "ml", case + ".npz"))
    u, z, Hd, t = d["u"], d["z"], d["H"], d["t"]
    dz = np.diff(np.concatenate([(-Hd)[None, :, None] * np.ones((u.shape[0], 1, 1)), z], axis=2), axis=2)
    ubt = (u * dz).sum(2) / dz.sum(2)
    ubc = u - ubt[:, :, None]
    axs[0].plot(t, np.sqrt((ubc ** 2).mean(axis=(1, 2))), label=lab)
    axs[1].plot(t, np.sqrt((ubt ** 2).mean(axis=1)), label=lab)
    # 近底一层的 RMS
    axs[2].plot(t, np.sqrt((ubc[:, :, 0] ** 2).mean(axis=1)), label=lab + " 贴底层")

axs[0].set_title("斜压分量 RMS（去掉深度平均）", fontsize=10)
axs[1].set_title("正压分量 RMS（深度平均）", fontsize=10)
axs[2].set_title("贴底层斜压速度 RMS", fontsize=10)
for a in axs:
    a.set_xlabel("时间 / 天"); a.set_ylabel("m s$^{-1}$"); a.legend(fontsize=8); a.grid(alpha=0.3)
    a.axvspan(3, 8, color="0.9", zorder=0)
    a.axvline(6.5, ls=":", color="k", lw=1)
axs[0].annotate("之前调和分析用的是 3–8 天窗口\n（正好覆盖整段增长）", xy=(5.4, 0.35),
                fontsize=8, ha="center", bbox=dict(fc="w", ec="0.6", alpha=0.9))
fig.tight_layout()
fig.savefig(os.path.join(R, "resonance_growth.png"), dpi=150, bbox_inches="tight")
fig.savefig(os.path.join(R, "resonance_growth.pdf"), bbox_inches="tight")

for case, lab, _ in CASES:
    d = np.load(os.path.join(PROJ, "data", "ml", case + ".npz"))
    u, z, Hd, t = d["u"], d["z"], d["H"], d["t"]
    dz = np.diff(np.concatenate([(-Hd)[None, :, None] * np.ones((u.shape[0], 1, 1)), z], axis=2), axis=2)
    ubc = u - ((u * dz).sum(2) / dz.sum(2))[:, :, None]
    r = np.sqrt((ubc ** 2).mean(axis=(1, 2)))
    print("%s  t=1d %.4f  t=3d %.4f  t=6d %.4f  t=8d %.4f  →  增长 %.1f 倍"
          % (lab, np.interp(1, t, r), np.interp(3, t, r), np.interp(6, t, r), r[-1], r[-1] / np.interp(1, t, r)))
