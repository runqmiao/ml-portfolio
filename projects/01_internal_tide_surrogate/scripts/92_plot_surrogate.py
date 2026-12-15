# -*- coding: utf-8 -*-
"""92_plot_surrogate.py —— 超分结果可视化（深度坐标版）。

用法：92_plot_surrogate.py <tag1> [<tag2> ...]
输出：results/surrogate_<tag>.png/.pdf、results/surrogate_diag.png
"""
import os, sys, json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import rcParams

rcParams["font.sans-serif"] = ["PingFang HK", "Heiti TC", "Songti SC", "Arial Unicode MS", "SimHei"]
rcParams["axes.unicode_minus"] = False

HERE = os.path.dirname(os.path.abspath(__file__)); PROJ = os.path.dirname(HERE)
R = os.path.join(PROJ, "results")
TAGS = sys.argv[1:]
NAME = {"fno": "FNO", "unet": "U-Net", "bilinear": "双线性",
        "unet_e": "U-Net（embargo 0.5 d）", "fno_e": "FNO（embargo 0.5 d）"}
x, hd = np.load(os.path.join(PROJ, "data", "ml", "schism_2dv_r06gz.npz"))["x_km"], \
    np.load(os.path.join(PROJ, "data", "ml", "schism_2dv_r06gz.npz"))["H"]


def field(ax, val, zz, ee, cmap_levels, label, cb=True):
    y = zz                                # zcor 本身就是相对水面的高程（负值向下）
    X = np.tile(x, (y.shape[1], 1)).T
    cf = ax.contourf(X, y, val, levels=cmap_levels, cmap="RdBu_r", extend="both", zorder=2)
    ax.fill_between(x, -hd.max() - 150, -hd, color="0.3", lw=0, zorder=1)
    ax.plot(x, -hd, color="k", lw=0.8)
    ax.set_ylim(-hd.max() - 150, 30)
    ax.set_xlim(0, x[-1])
    ax.set_title(label, fontsize=10)
    ax.set_ylabel("水深 / m")
    return cf


for tag in TAGS:
    d = np.load(os.path.join(R, "pred_%s.npz" % tag))
    pred, truth, base = d["pred"][:, 0], d["truth"][:, 0], d["base"][:, 0]
    Zs, Es, tval = d["z_val"], d["elev_val"], d["t_val"]
    k = int(np.argmax([np.abs(truth[i]).max() for i in range(len(truth))]))
    vm = np.percentile(np.abs(truth[k]), 99)
    lv = np.linspace(-vm, vm, 41)

    fig, axs = plt.subplots(2, 2, figsize=(11.5, 7.6), sharex=True, sharey=True)
    field(axs[0, 0], truth[k], Zs[k], Es[k], lv, "SCHISM 真值（细网格）")
    field(axs[0, 1], pred[k], Zs[k], Es[k], lv, "%s 预测" % NAME.get(tag, tag))
    field(axs[1, 0], base[k], Zs[k], Es[k], lv, "双线性插值基线")
    cf = field(axs[1, 1], pred[k] - truth[k], Zs[k], Es[k], lv, "%s − 真值" % NAME.get(tag, tag))
    axs[1, 1].set_xlabel("断面距离 / km"); axs[1, 0].set_xlabel("断面距离 / km")
    fig.colorbar(cf, ax=axs.ravel().tolist(), shrink=0.82, label="斜压速度 / (m s$^{-1}$)")
    fig.suptitle("%s：粗网格（水平 4×、垂向 3× 降采样）→ 细网格重建（验证帧 t=%.2f d）"
                 % (NAME.get(tag, tag), tval[k]), fontsize=11)
    fig.savefig(os.path.join(R, "surrogate_%s.png" % tag), dpi=150, bbox_inches="tight")
    fig.savefig(os.path.join(R, "surrogate_%s.pdf" % tag), bbox_inches="tight")
    plt.close(fig)

fig, axs = plt.subplots(1, 3, figsize=(13, 3.6))
for tag in TAGS:
    hist = np.load(os.path.join(R, "pred_%s.npz" % tag))["hist"]
    if hist.size:
        axs[0].plot(hist[:, 0], hist[:, 1], label="%s 训练" % NAME.get(tag, tag))
        axs[0].plot(hist[:, 0], hist[:, 2], "--", label="%s 验证" % NAME.get(tag, tag), alpha=0.7)
axs[0].set_yscale("log"); axs[0].set_xlabel("epoch"); axs[0].set_ylabel("MSE（归一化）")
axs[0].legend(fontsize=8); axs[0].set_title("训练/验证损失（按时间切分，不打乱）", fontsize=10)

for tag in TAGS:
    d = np.load(os.path.join(R, "pred_%s.npz" % tag))
    pr, tr, bl = d["pred"][:, 0], d["truth"][:, 0], d["base"][:, 0]
    axs[1].plot(np.arange(61) + 0.5, np.sqrt(((pr - tr) ** 2).mean(axis=(0, 1))), label=NAME.get(tag, tag))
    if tag == TAGS[0]:
        axs[1].plot(np.arange(61) + 0.5, np.sqrt(((bl - tr) ** 2).mean(axis=(0, 1))), "k--", lw=1, label="基线")
axs[1].set_xlabel("层号（0=底，61=表）"); axs[1].set_ylabel("RMSE / (m s$^{-1}$)")
axs[1].set_title("逐层误差（近底层是重点）", fontsize=10); axs[1].legend(fontsize=8)

for tag in TAGS:
    d = np.load(os.path.join(R, "pred_%s.npz" % tag))
    pr, tr, bl = d["pred"][:, 0], d["truth"][:, 0], d["base"][:, 0]
    axs[2].plot(x, np.sqrt(((pr - tr) ** 2).mean(axis=(0, 2))), label=NAME.get(tag, tag))
    if tag == TAGS[0]:
        axs[2].plot(x, np.sqrt(((bl - tr) ** 2).mean(axis=(0, 2))), "k--", lw=1, label="基线")
axs[2].set_xlabel("断面距离 / km"); axs[2].set_ylabel("RMSE / (m s$^{-1}$)")
axs[2].set_title("逐列误差（陡坡段是重点）", fontsize=10); axs[2].legend(fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(R, "surrogate_diag.png"), dpi=150, bbox_inches="tight")
fig.savefig(os.path.join(R, "surrogate_diag.pdf"), bbox_inches="tight")
plt.close(fig)

for tag in TAGS:
    m = json.load(open(os.path.join(R, "metrics_%s.json" % tag)))
    print(tag, "相对L2 %.2f%%  基线 %.2f%%" % (100 * m["val"]["relL2"], 100 * m["val"]["relL2_base"]))
print("saved")
