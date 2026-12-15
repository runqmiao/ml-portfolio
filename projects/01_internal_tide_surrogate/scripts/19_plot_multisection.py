#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
19_plot_multisection.py
跨断面泛化的四联图：
A  45 条断面的几何多样性（4 组代表断面的水深剖面 + 归一化 |L| 能量包络）
B  活跃区残差 RMSE：B0 / B1 / NN（5 折均值±标准差）
C  训练断面数 → 活跃区误差（1/2/4/8/16/30 条）
D  一条留出断面的残差场对比：真值 / NN / B1（σ–x 图），附单列垂向廓线

运行环境：~/anaconda3/envs/ML/bin/python
"""
import os
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import cm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MS = os.path.join(ROOT, "synthetic", "multisection")
d = np.load(os.path.join(MS, "sections.npz"), allow_pickle=True)
m = json.load(open(os.path.join(MS, "multi_metrics.json"), encoding="utf-8"))
p = np.load(os.path.join(MS, "multi_pred.npz"), allow_pickle=True)

names, groups = d["names"], d["groups"]
Lx, sr, sig = d["Lx"], d["sr"], d["sig"]
H, Ln, eps = d["H"], d["Ln"], d["eps"]
Ere, Lre = eps.real, Ln.real
truth = Lre + Ere
epsB1, epsNN = p["eps_B1"], p["eps_NN"]
amp_w = float(d["amp"][0].mean())

plt.rcParams.update({"font.size": 9, "axes.linewidth": 0.8,
                     "font.sans-serif": ["Heiti SC", "Songti SC", "DejaVu Sans"],
                     "axes.unicode_minus": False})
fig = plt.figure(figsize=(14, 10))

# ---------------- A 几何多样性 ----------------
ax = fig.add_subplot(2, 2, 1)
cols = {"R": "#2E6DA4", "L": "#C0504D", "S": "#4F8A5B", "T": "#7F6084"}
shown = []
for g in ("R", "L", "S", "T"):
    idx = np.where(groups == g)[0]
    i = idx[len(idx) // 2]
    shown.append(i)
    ax.plot(sr[i], H[i], color=cols[g], lw=1.6, label="%s 组：%s" % (g, names[i]))
ax.fill_between([0, 1], [0, 0], [-1, -1], alpha=0)
ax2 = ax.twinx()
for g in ("R", "L", "S", "T"):
    idx = np.where(groups == g)[0]
    pk = np.array([np.abs(Ln[k]).max(axis=1) for k in idx])
    ax2.plot(np.linspace(0, 1, pk.shape[1]), pk.mean(axis=0), color=cols[g],
             lw=1.0, ls="--", alpha=0.85)
ax.set_xlabel("相对位置 s/Lx"); ax.set_ylabel("水深 H (m)")
ax2.set_ylabel("|L|/断面峰值（组内平均）", color="#666")
ax.set_title("A  45 条断面：几何与线性解形态差异", loc="left", fontweight="bold")
ax.legend(fontsize=8, loc="upper left"); ax.grid(alpha=0.25)

# ---------------- B 活跃区误差 ----------------
ax = fig.add_subplot(2, 2, 2)
fm, fs = m["fold_mean"], m["fold_sd"]
labels = ["B0 零修正", "B1 单系数 α", "NN 跨断面"]
keys = ["act_B0", "act_B1", "act_NN"]
vals = [fm[k] for k in keys]
errs = [fs[k] for k in keys]
bars = ax.bar(labels, vals, yerr=errs, capsize=4,
              color=["#B0B0B0", "#E0A458", "#2E6DA4"], width=0.55)
for b, v in zip(bars, vals):
    ax.text(b.get_x() + b.get_width() / 2, v * 1.02, "%.4f" % v, ha="center", fontsize=9)
ax.set_ylabel("活跃区残差 RMSE（无量纲）")
ax.set_title("B  未见断面上的残差误差（5 折）", loc="left", fontweight="bold")
imp_b0 = 100 * (1 - fm["act_NN"] / fm["act_B0"])
imp_b1 = 100 * (1 - fm["act_NN"] / fm["act_B1"])
ax.set_ylim(0, max(vals) * 1.45)
ax.text(0.02, 0.99, "NN 相对 B0 降 %.0f%%、相对 B1 降 %.1f%%（≈持平）" % (imp_b0, imp_b1),
        transform=ax.transAxes, fontsize=8, color="#333", va="top")
ax.text(0.02, 0.90, "合成目标是可分离的 λ(x)·g(σ)·|L|L，单系数基线已接近最优",
        transform=ax.transAxes, fontsize=8, color="#666", va="top")
ax.grid(axis="y", alpha=0.25)

# ---------------- C 训练断面数 ----------------
ax = fig.add_subplot(2, 2, 3)
c = m["n_train_curve"]
xs = [x["n_sections"] for x in c]
ys = [x["act_NN"] for x in c]
yo = [x["corr_NN"] for x in c]
ax.plot(xs, ys, "o-", color="#2E6DA4", label="活跃区 RMSE")
ax.plot(xs, yo, "s--", color="#888", label="全断面 RMSE")
ax.set_xscale("log"); ax.set_xticks(xs); ax.set_xticklabels([str(v) for v in xs])
ax.set_xlabel("参与训练的断面数（对数轴）"); ax.set_ylabel("留出断面 RMSE")
ax.set_title("C  跨断面迁移的数据效率", loc="left", fontweight="bold")
ax.annotate("1 条→%.4f [0.0119]" % ys[0] if False else "1 条→%.4f" % ys[0], (xs[0], ys[0]), textcoords="offset points",
            xytext=(6, 8), fontsize=8)
ax.annotate("30 条→%.4f" % ys[-1], (xs[-1], ys[-1]), textcoords="offset points",
            xytext=(-56, 10), fontsize=8)
ax.text(0.05, 0.42, "1 条断面：%.4f\n30 条断面：%.4f\n降 %.1f 倍"
        % (ys[0], ys[-1], ys[0] / ys[-1]), transform=ax.transAxes, fontsize=8,
        color="#333", va="top")
ax.legend(fontsize=8); ax.grid(alpha=0.25)

# ---------------- D 留出断面的近底残差廓线 ----------------
ax = fig.add_subplot(2, 2, 4)
te_idx = np.where(p["fold_of"] == 0)[0]
# 选活跃区残差能量最大的一条留出断面
score = [np.mean((Ere[i][active_dummy] if False else Ere[i][np.abs(Ere[i]) >= 0.3 * np.abs(Ere[i]).max()]) ** 2)
         for i in te_idx]
worst = te_idx[int(np.argmax(score))]
sig_near = int(np.argmin(np.abs(sig - 0.90)))
ax.plot(sr[worst], Ere[worst][:, sig_near], color="k", lw=2.2, label="真值 ε（合成）")
ax.plot(sr[worst], epsNN[worst][:, sig_near], color="#2E6DA4", lw=1.6, label="NN 预测")
ax.plot(sr[worst], epsB1[worst][:, sig_near], color="#E0A458", lw=1.4, ls="--", label="B1 单系数")
ax.axhline(0, color="#999", lw=0.6)
ax.set_xlabel("相对位置 s/Lx"); ax.set_ylabel("ε（无量纲，σ=0.90 近底层）")
ax.set_title("D  %s：近底残差廓线（留出断面）" % names[worst], loc="left", fontweight="bold")
ax.legend(fontsize=8); ax.grid(alpha=0.25)
e_nn = np.sqrt(np.mean((epsNN[worst] - Ere[worst]) ** 2))
e_b1 = np.sqrt(np.mean((epsB1[worst] - Ere[worst]) ** 2))
ax.text(0.03, 0.92, "全断面 RMSE：NN %.4f，B1 %.4f（%s 组，amp=%.2f m/s）"
        % (e_nn, e_b1, groups[worst], amp_w), transform=ax.transAxes, fontsize=8)

fig.text(0.01, 0.985, "CELT 线性内潮 + 残差网络  |  跨断面泛化（45 条断面，5 折留断面验证）",
         fontsize=13, fontweight="bold")
fig.text(0.01, 0.955,
         "常态 RMSE 被大量零残差区稀释，B 与 C 均取活跃区（|ε|≥30%% 断面峰值，%% 采样像素）",
         fontsize=9, color="#555")
fig.tight_layout(rect=[0, 0, 1, 0.94])
out = os.path.join(ROOT, "synthetic", "multisection", "跨断面泛化.png")
fig.savefig(out, dpi=200, bbox_inches="tight")
print("已保存:", out)
print("D 面板断面：%s（%s 组，ε 峰 %.3f）" % (names[worst], groups[worst], np.abs(Ere[worst]).max()))
