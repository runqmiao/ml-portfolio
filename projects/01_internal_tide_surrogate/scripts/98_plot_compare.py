# -*- coding: utf-8 -*-
"""98_plot_compare.py —— 跨算例 / 归一化策略对比图。"""
import os, json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import rcParams

rcParams["font.sans-serif"] = ["PingFang HK", "Heiti TC", "Songti SC", "Arial Unicode MS", "SimHei"]
rcParams["axes.unicode_minus"] = False

HERE = os.path.dirname(os.path.abspath(__file__)); PROJ = os.path.dirname(HERE)
R = os.path.join(PROJ, "results")


def get(tag):
    m = json.load(open(os.path.join(R, "metrics_%s.json" % tag)))
    return m["val"] if "val" in m else m


ITEMS = [("unet", "同域\n全局归一化"), ("mc_2c_sn", "同域\n自归一化"),
         ("mc_amp_g", "跨振幅\n全局归一化"), ("mc_amp_sn", "跨振幅\n自归一化")]
labels, l2, nb, lb = [], [], [], []
for tag, lab in ITEMS:
    m = get(tag)
    labels.append(lab); l2.append(100 * m["relL2"]); nb.append(m["rmse_nb"])
    lb.append(100 * m["relL2_base"])

fig, axs = plt.subplots(1, 2, figsize=(10.5, 3.8))
w = 0.36
for ax, val, base, ttl, ylab in [(axs[0], l2, lb, "相对 L2 误差", "%"),
                                 (axs[1], nb, None, "近底层 RMSE", "m s$^{-1}$")]:
    xs = np.arange(len(labels))
    ax.bar(xs - w / 2, val, w, color="#4878a8", label="U-Net")
    if base is not None:
        ax.bar(xs + w / 2, base, w, color="0.65", label="双线性基线")
        for i, v in enumerate(base):
            ax.text(xs[i] + w / 2, v + max(val) * 0.02, "%.1f" % v, ha="center", fontsize=8)
    ax.set_xticks(xs); ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel(ylab); ax.set_title(ttl, fontsize=10); ax.legend(fontsize=8)
    for i, v in enumerate(val):
        ax.text(xs[i] - w / 2, v + max(val) * 0.02, ("%.2f" if base is not None else "%.4f") % v,
                ha="center", fontsize=8)

fig.suptitle("归一化策略 × 跨振幅迁移（U-Net）", fontsize=11)
fig.tight_layout()
fig.savefig(os.path.join(R, "cross_case.png"), dpi=150, bbox_inches="tight")
fig.savefig(os.path.join(R, "cross_case.pdf"), bbox_inches="tight")
print("saved results/cross_case.png")
