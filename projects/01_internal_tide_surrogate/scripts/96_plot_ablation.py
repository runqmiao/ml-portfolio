# -*- coding: utf-8 -*-
"""96_plot_ablation.py —— 消融实验汇总图。"""
import os, json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import rcParams

rcParams["font.sans-serif"] = ["PingFang HK", "Heiti TC", "Songti SC", "Arial Unicode MS", "SimHei"]
rcParams["axes.unicode_minus"] = False

HERE = os.path.dirname(os.path.abspath(__file__)); PROJ = os.path.dirname(HERE)
R = os.path.join(PROJ, "results")
ITEMS = [("unet_e", "完整模型"), ("abl_e_phase", "去掉潮相位"), ("abl_e_H", "去掉水深"),
         ("abl_e_sigma", "去掉层位置"), ("abl_e_grad", "去掉剪切梯度损失")]
SEEDS = ["unet_e", "seed1", "seed2"]

names, l2, nb = [], [], []
for tag, lab in ITEMS:
    m = json.load(open(os.path.join(R, "metrics_%s.json" % tag)))["val"]
    names.append(lab); l2.append(100 * m["relL2"]); nb.append(m["rmse_nb"])
base = json.load(open(os.path.join(R, "metrics_unet_e.json")))["val"]["relL2_base"] * 100
sv = [100 * json.load(open(os.path.join(R, "metrics_%s.json" % t)))["val"]["relL2"] for t in SEEDS]
sn = [json.load(open(os.path.join(R, "metrics_%s.json" % t)))["val"]["rmse_nb"] for t in SEEDS]
sd_l2, sd_nb = float(np.std(sv, ddof=1)), float(np.std(sn, ddof=1))
print("种子间：L2 %.2f±%.2f%%   近底 %.4f±%.4f" % (np.mean(sv), sd_l2, np.mean(sn), sd_nb))

fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
axs[0].bar(range(len(names)), l2, color="#4878a8", yerr=sd_l2, capsize=3,
           error_kw=dict(lw=1, ecolor="0.3"))
axs[0].axhline(base, ls="--", color="k", lw=1, label="双线性基线 %.1f%%" % base)
axs[0].set_xticks(range(len(names))); axs[0].set_xticklabels(names, rotation=18, fontsize=9)
axs[0].set_ylabel("验证集相对 L2 / %"); axs[0].legend(fontsize=8)
axs[0].set_title("消融：相对误差（误差棒=种子间 1σ）", fontsize=10)
for i, v in enumerate(l2):
    axs[0].text(i, v + 0.3, "%.2f" % v, ha="center", fontsize=8)

axs[1].bar(range(len(names)), nb, color="#c0603c", yerr=sd_nb, capsize=3,
           error_kw=dict(lw=1, ecolor="0.3"))
axs[1].set_xticks(range(len(names))); axs[1].set_xticklabels(names, rotation=18, fontsize=9)
axs[1].set_ylabel("近底 6 层 RMSE / (m s$^{-1}$)")
axs[1].set_title("消融：近底层误差", fontsize=10)
for i, v in enumerate(nb):
    axs[1].text(i, v + 0.001, "%.4f" % v, ha="center", fontsize=8)

fig.suptitle("输入通道与损失项消融（U-Net，同域验证，embargo 0.5 d）", fontsize=11)
fig.tight_layout()
fig.savefig(os.path.join(R, "ablation.png"), dpi=150, bbox_inches="tight")
fig.savefig(os.path.join(R, "ablation.pdf"), bbox_inches="tight")
print("相对L2:", " ".join("%s=%.2f%%" % (n, v) for n, v in zip(names, l2)))
print("近底RMSE:", " ".join("%s=%.4f" % (n, v) for n, v in zip(names, nb)))
