# -*- coding: utf-8 -*-
"""00_all_experiments.py —— 一页纸结果总览（3 面板）

(a) 六个旋钮的 Δ（各自同批对照），标注"被哪个对照否掉"、有种子复核的画误差棒
(b) 7 留一基线 vs 双线性：总/时均/扰动（体积加权）
(c) 唯一的正结果：r01 上 col192 vs UNet，两个种子
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

for f in ["PingFang HK", "Hiragino Sans GB", "Arial Unicode MS"]:
    try:
        font_manager.findfont(f, fallback_to_default=False); plt.rcParams["font.family"] = f; break
    except Exception:
        continue
plt.rcParams["axes.unicode_minus"] = False

fig = plt.figure(figsize=(14.5, 5.2))
gs = fig.add_gridspec(1, 3, wspace=.34, width_ratios=[1.5, 1, 1])

# ---------------- (a) 六个旋钮
ax = fig.add_subplot(gs[0, 0])
arms = [("体积加权 loss", -0.6, 0.6, "种子噪声 0.6 pp"),
        ("时间上下文", -0.84, 0.0, "零通道对照吃掉"),
        ("静态修正场", -0.15, 0.73, "seed 符号翻转"),
        ("时均场条件化", +0.46, 0.0, "信息已在输入"),
        ("列式共享权重", +2.43, 0.0, "参数加 8 倍无用"),
        ("均值一致性", -1.14, 1.69, "seed1 反转 +2.24")]
y = np.arange(len(arms))[::-1]
for yy, (nm, d, err, why) in zip(y, arms):
    c = "#a63603" if d > 0 else "#08519c"
    ax.barh(yy, d, .55, color=c, alpha=.85)
    if err > 0:
        ax.errorbar(d, yy, xerr=err, fmt="none", ecolor="k", capsize=4, lw=1.2)
    tx = 2.72
    ax.text(tx, yy, ("%+.2f" % d), va="center", ha="left", fontsize=8.5, color="#222222")
    ax.text(4.30, yy, why, va="center", ha="left", fontsize=7.5, color="#555555")
ax.axvline(0, color="k", lw=.9)
ax.set_yticks(y); ax.set_yticklabels([a[0] for a in arms], fontsize=9)
ax.set_xlim(-3.4, 6.6); ax.set_xlabel("Δ 总误差（pp，正 = 更差）")
ax.set_title("(a) 六个旋钮全部被对照否掉", fontsize=11)
ax.grid(axis="x", alpha=.25)

# ---------------- (b) 基线 vs 双线性
ax = fig.add_subplot(gs[0, 1])
groups = ["总", "时均", "扰动"]
uni = [9.8, 6.8, 16.2]
vol = [15.4, 14.4, 23.1]
bil = [17.7, 14.3, 23.8]
x = np.arange(3); w = .26
ax.bar(x - w, bil, w, label="双线性", color="#bdbdbd")
ax.bar(x, uni, w, label="UNet（未加权）", color="#9ecae1")
ax.bar(x + w, vol, w, label="UNet（体积加权）", color="#08519c")
for i in range(3):
    ax.text(x[i] - w, bil[i] + .4, "%.1f" % bil[i], ha="center", fontsize=7.5)
    ax.text(x[i], uni[i] + .4, "%.1f" % uni[i], ha="center", fontsize=7.5)
    ax.text(x[i] + w, vol[i] + .4, "%.1f" % vol[i], ha="center", fontsize=7.5)
ax.set_xticks(x); ax.set_xticklabels(groups)
ax.set_ylabel("相对 L2（%）"); ax.set_ylim(0, 29)
ax.set_title("(b) 7 留一基线：时均场是主战场", fontsize=11)
ax.legend(fontsize=7, frameon=False, loc="upper left"); ax.grid(axis="y", alpha=.25)

# ---------------- (c) r01 正结果
ax = fig.add_subplot(gs[0, 2])
data = [("UNet\nseed0", 12.64, 9.20, 25.15, "#9ecae1"),
        ("col192\nseed0", 10.58, 6.97, 22.59, "#08519c"),
        ("UNet\nseed1", 11.90, 8.94, 23.03, "#fdd0a2"),
        ("col192\nseed1", 10.15, 6.56, 21.94, "#a63603")]
xs = np.arange(4)
for i, (nm, tot, mn, an, c) in enumerate(data):
    ax.bar(i, tot, .55, color=c)
    ax.text(i, tot + .25, "%.1f" % tot, ha="center", fontsize=8.5, weight="bold")
ax.set_xticks(xs); ax.set_xticklabels([d[0] for d in data], fontsize=8)
ax.set_ylabel("体积加权总误差（%）"); ax.set_ylim(0, 15)
ax.set_title("(c) r01：列式网络两 seed 一致更好", fontsize=11)
ax.grid(axis="y", alpha=.25)

fig.suptitle("CELT + 残差网络：一页纸结果总览（7 留一，t≥4 d，81 帧）", fontsize=13, y=1.0)
fig.savefig("results/00_all_experiments.png", dpi=160, bbox_inches="tight")
fig.savefig("results/00_all_experiments.pdf", bbox_inches="tight")
print("saved results/00_all_experiments.png")
