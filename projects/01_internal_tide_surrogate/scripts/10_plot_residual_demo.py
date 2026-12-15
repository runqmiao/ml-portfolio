#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
10_plot_residual_demo.py —— 合成残差验证四联图（含两种评估协议）
A 修正强度沿断面：真值 / 网络在留出列的预测 / λ(x)
B x≈135 km 垂向剖面（线性解 / 真值 / 真修正 / 网络预测修正，修正放大 10 倍）
C 两种协议三基线对比（整块留出=外推；交错留出=插值）
D 误差沿断面：外推协议在信号区高于零基线，插值协议低于零基线
运行环境：~/anaconda3/envs/ML/bin/python
"""
import os
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SYN = os.path.join(ROOT, "synthetic")
d = np.load(os.path.join(SYN, "residual_pred.npz"))
m = json.load(open(os.path.join(SYN, "residual_metrics.json")))
X, sig, L, eps, truth = d["X"], d["sig"], d["L"], d["eps"], d["truth"]
eps_b1, eps_nn = d["eps_b1"], d["eps_nn"]
eps_b1_i, eps_nn_i = d["eps_b1_interp"], d["eps_nn_interp"]
mte = d["m_te_interp"].astype(bool)

fig, ax = plt.subplots(2, 2, figsize=(14.5, 10.2))

# A 修正强度沿断面
a = ax[0, 0]
a.plot(X, np.abs(eps).max(axis=1), lw=2.2, color="#c0392b", label="真实修正 max|ε|")
a.plot(X[mte], np.abs(eps_nn_i[mte]).max(axis=1), "o", ms=4.5, color="#2980b9",
       label="网络预测（留出列）")
a.set_xlabel("沿断面 x (km)"); a.set_ylabel("修正项峰值 |ε| (m/s)")
a2 = a.twinx()
a2.plot(X, d["lam"], color="#7f8c8d", lw=1.0, alpha=0.75)
a2.set_ylabel("λ(x)（构造用系数）", color="#7f8c8d"); a2.tick_params(axis="y", colors="#7f8c8d")
a.set_title("A 网络在留出列上恢复了修正的沿断面包络", fontsize=13, loc="left")
a.legend(fontsize=9.5, loc="upper left"); a.grid(alpha=0.3)

# B 垂向剖面（取留出列中离 135 km 最近者）
a = ax[0, 1]
cand = np.where(mte)[0]
i = cand[np.argmin(np.abs(X[cand] - 135))]
a.plot(L[i], sig, color="#2c3e50", lw=2.2, label="CELT 线性解 L")
a.plot(truth[i], sig, color="#c0392b", lw=2.2, label="合成真值 L+ε")
a.plot(eps[i] * 10, sig, color="#e67e22", lw=1.6, ls="--", label="真实修正 ε（×10）")
a.plot(eps_nn_i[i] * 10, sig, color="#2980b9", lw=1.6, ls=":", label="网络预测 ε̂（×10）")
a.invert_yaxis(); a.set_xlabel("速度 (m/s)"); a.set_ylabel("σ = z/H（0 海面 → 1 海底）")
a.set_title("B x≈%.0f km 垂向结构（修正放大 10 倍）" % X[i], fontsize=13, loc="left")
a.legend(fontsize=9, loc="lower left"); a.grid(alpha=0.3)

# C 两种协议对比
a = ax[1, 0]
ext = [r for r in m["folds"]]
e_b0 = np.mean([r["corr_B0"] for r in ext]); e_b1 = np.mean([r["corr_B1"] for r in ext])
e_nn = np.mean([r["corr_NN"] for r in ext])
ip = m["interp"]
groups = [("整块留出\n（外推）", [e_b0, e_b1, e_nn]),
          ("交错留出\n（插值）", [ip["corr_B0"], ip["corr_B1"], ip["corr_NN"]])]
w = 0.24
for g, (lab, vals) in enumerate(groups):
    base = g * 1.35
    for j, (v, c, nm) in enumerate(zip(vals, ["#95a5a6", "#27ae60", "#2980b9"],
                                      ["B0", "B1", "NN"])):
        a.bar(base + (j - 1) * w, v, w, color=c,
              label=nm if g == 0 else None,
              hatch=None if g == 0 else "//", edgecolor="white")
        a.text(base + (j - 1) * w, v + 0.0002, "%.4f" % v, ha="center", fontsize=8.2, rotation=90)
a.set_xticks([0, 1.35])
a.set_xticklabels([g[0] for g in groups], fontsize=10)
a.set_ylabel("修正项 RMSE (m/s)")
a.set_title("C 同一模型、两种协议：外推全输，插值全赢", fontsize=13, loc="left")
a.bar(0, 0, 0, color="#95a5a6", label="B0 零修正")
a.bar(0, 0, 0, color="#27ae60", label="B1 单系数")
a.bar(0, 0, 0, color="#2980b9", label="NN 残差网络")
a.legend(fontsize=9.5, loc="upper right"); a.grid(alpha=0.3, axis="y")

# D 误差沿断面（两种协议）
a = ax[1, 1]
def colerr(pred, ref):
    return np.sqrt(np.mean((pred - ref) ** 2, axis=1))
e_ext = colerr(eps_nn, eps)
e_int = np.where(mte, colerr(np.nan_to_num(eps_nn_i), np.where(mte[:, None], eps, 0)), np.nan)
b0 = colerr(np.zeros_like(eps), eps)
b1 = colerr(eps_b1, eps)

def smooth(v, k=41):
    v = v.astype(float).copy()
    out = np.full_like(v, np.nan)
    for i in range(v.size):
        lo, hi = max(0, i - k // 2), min(v.size, i + k // 2)
        seg = v[lo:hi]; seg = seg[np.isfinite(seg)]
        if seg.size >= 3:
            out[i] = seg.mean()
    return out

a.plot(X, smooth(b0), color="#95a5a6", lw=1.6, label="B0 零修正")
a.plot(X, smooth(b1), color="#27ae60", lw=1.6, label="B1 单系数")
a.plot(X, smooth(e_ext), color="#e74c3c", lw=2.0, label="NN 外推协议")
a.plot(X, smooth(e_int), color="#2980b9", lw=2.2, label="NN 插值协议")
a.axvspan(100, 150, color="#f1c40f", alpha=0.15)
a.annotate("信号区 100–150 km\n插值协议低于零基线，\n外推协议高于零基线",
           xy=(125, max(np.nanmax(smooth(e_ext)), np.nanmax(smooth(b1))) * 0.55),
           ha="center", fontsize=10.5, color="#7a5a00")
a.set_xlabel("沿断面 x (km)"); a.set_ylabel("逐列 RMSE（41 列滑动平均，m/s）")
a.set_title("D 误差沿断面：能力边界出现在信号区", fontsize=13, loc="left")
a.legend(fontsize=9.5); a.grid(alpha=0.3)

ip = m["interp"]
fig.suptitle("CELT + 残差网络 · 合成数据框架验证（非真实海洋真值）", fontsize=16, y=0.985)
fig.text(0.5, 0.947,
         "网络能插值（%.4f m/s，比零修正 %.4f 降 %.1f%%），不能外推（%.4f，比零修正差 %.0f%%）——"
         "边界由评估协议暴露，不是网络本身失效。"
         % (ip["corr_NN"], ip["corr_B0"], 100 * (1 - ip["corr_NN"] / ip["corr_B0"]),
            e_nn, 100 * (e_nn / e_b0 - 1)),
         ha="center", va="top", fontsize=11.5, color="#555")
fig.tight_layout(rect=[0, 0, 1, 0.895])
out = os.path.join(SYN, "合成残差_验证图.png")
fig.savefig(out, dpi=170, facecolor="white")

fig.canvas.draw()
r = fig.canvas.get_renderer(); inv = fig.transFigure.inverted()
def box(art):
    b = art.get_window_extent(renderer=r).transformed(inv)
    return b.y0, b.y1
note, sup = box(fig.texts[1]), box(fig.texts[0])
top_ax = max(box(a.title)[1] for a in ax.flat)
print("排版自检：副标题 %.3f–%.3f，面板标题顶 %.3f，间距 %.3f；主标题底 %.3f"
      % (note[0], note[1], top_ax, note[0] - top_ax, sup[0]))
print("已输出:", out)
