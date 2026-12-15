#!/usr/bin/env python
"""131_mean_loss_ab.py —— 均值一致性损失 A/B 四面板
(a) 逐断面总误差：λ=0 / λ=1 两臂 × 两个 seed，对基线
(b) λ 扫描（0/0.3/1.0）在 seed0 上的总/时均/扰动
(c) 配对差 Δ(λ=1 − λ=0) 逐断面：seed0 vs seed1 —— 看符号是否翻转
(d) 训练预算差异：每轮优化步数（基线逐帧 58 步 vs 窗口取样 4~5 步）
"""
import json, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

for f in ["PingFang HK", "Hiragino Sans GB", "Arial Unicode MS"]:
    try:
        font_manager.findfont(f, fallback_to_default=False)
        plt.rcParams["font.family"] = f
        break
    except Exception:
        continue
plt.rcParams["axes.unicode_minus"] = False

R = "results/"
def L(s):
    d = json.load(open(R + "band_metrics%s.json" % s))
    return d, [c for c in d if c != "_mean"]

D = {}
for k, s in [("base", "_sta_ctl"), ("l0s0", "_mlm0"), ("l3s0", "_mlm03"), ("l1s0", "_mlm10"),
             ("l0s1", "_mls1m0"), ("l1s1", "_mls1m10")]:
    D[k] = L(s)

cases = [c for c in D["base"][0] if c != "_mean"]
lab = [c.replace("schism_2dv_", "") for c in cases]
def w(k, c, f="w_relL2"): return 100 * D[k][0][c][f]

fig = plt.figure(figsize=(13, 9))
gs = fig.add_gridspec(2, 2, hspace=0.34, wspace=0.24)

# (a)
ax = fig.add_subplot(gs[0, 0])
x = np.arange(len(cases)); bw = 0.17
series = [("base", "基线（逐帧训练）", "#555555"), ("l0s0", "λ=0 seed0", "#9ecae1"),
          ("l1s0", "λ=1.0 seed0", "#08519c"), ("l0s1", "λ=0 seed1", "#fdd0a2"),
          ("l1s1", "λ=1.0 seed1", "#a63603")]
for i, (k, nm, col) in enumerate(series):
    ax.bar(x + (i - 2) * bw, [w(k, c) for c in cases], bw, label=nm, color=col, edgecolor="w", lw=.4)
ax.set_xticks(x); ax.set_xticklabels(lab)
ax.set_ylabel("体积加权相对 L2（%）"); ax.set_title("(a) 逐断面总误差：均值项在两个种子上符号相反", fontsize=11)
ax.legend(fontsize=7.5, ncol=2, frameon=False); ax.grid(axis="y", alpha=.25)
ax.set_ylim(0, 26)

# (b)
ax = fig.add_subplot(gs[0, 1])
lams = [0, 0.3, 1.0]
for f, nm, mk, col in [("w_relL2", "总", "o", "#08519c"), ("w_relL2_mean", "时均", "s", "#d94801"),
                       ("w_relL2_anom", "扰动", "^", "#238b45")]:
    ys = [np.mean([w(k, c, f) for c in cases]) for k in ["l0s0", "l3s0", "l1s0"]]
    ax.plot(lams, ys, marker=mk, color=col, label=nm, lw=1.8, ms=6)
    for xx, yy in zip(lams, ys):
        ax.annotate("%.1f" % yy, (xx, yy), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=7.5, color=col)
ax.set_xlabel("时均项权重 λ"); ax.set_ylabel("体积加权相对 L2（%）")
ax.set_title("(b) seed0：λ 越大越好（但 seed1 反转）", fontsize=11)
ax.legend(fontsize=8, frameon=False); ax.grid(alpha=.25); ax.set_xticks(lams)

# (c)
ax = fig.add_subplot(gs[1, 0])
d0 = np.array([w("l1s0", c) - w("l0s0", c) for c in cases])
d1 = np.array([w("l1s1", c) - w("l0s1", c) for c in cases])
ax.axhline(0, color="k", lw=.8)
ax.bar(x - 0.19, d0, 0.36, label="seed0", color="#08519c")
ax.bar(x + 0.19, d1, 0.36, label="seed1", color="#a63603")
ax.set_xticks(x); ax.set_xticklabels(lab); ax.set_ylabel("Δ 总误差 = λ1 − λ0（%）")
ax.set_title("(c) 配对差：仅 r01/seed0 一个亮点，换种子即反向", fontsize=11)
ax.legend(fontsize=8, frameon=False); ax.grid(axis="y", alpha=.25)
ax.text(.02, .95, "负 = 均值项有用", transform=ax.transAxes, fontsize=8, va="top", color="#08519c")

# (d)
ax = fig.add_subplot(gs[1, 1])
bars = [("基线\n逐帧 8 帧/步", 58, "#555555"), ("窗口取样\n4 窗×21 帧/步", 4.5, "#9ecae1")]
ax.bar([b[0] for b in bars], [b[1] for b in bars], color=[b[2] for b in bars], width=.5)
for i, b in enumerate(bars):
    ax.text(i, b[1] + 1.5, "%.0f 步/轮" % b[1], ha="center", fontsize=10)
ax.set_ylabel("每轮优化步数"); ax.set_ylim(0, 70)
ax.set_title("(d) 干扰项：窗口取样把优化步数压到 1/13", fontsize=11)
ax.grid(axis="y", alpha=.25)
ax.text(.5, .52, "帧预算相同，梯度更新少 13 倍\n绝对误差被结构性拖累，\n不能与基线逐帧臂直接比高低", transform=ax.transAxes, fontsize=8.5, va="top", ha="center", bbox=dict(fc="w", ec="none", alpha=.85))

fig.suptitle("均值一致性损失 A/B：时均项无跨种子可复现收益", fontsize=13, y=.975)
fig.savefig(R + "meanloss_ab.png", dpi=160, bbox_inches="tight")
fig.savefig(R + "meanloss_ab.pdf", bbox_inches="tight")
print("saved", R + "meanloss_ab.png")
