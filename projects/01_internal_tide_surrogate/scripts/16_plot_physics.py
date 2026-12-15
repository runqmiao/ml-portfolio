#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
16_plot_physics.py —— 物理约束结果出图与乘法阻尼诊断（任务 3）

回答两个问题：
 1) L1（流函数硬约束）到底带来了什么 —— 净输运、拟合精度
 2) L2（能通量单调）为什么加性残差修不动 —— 灵敏度 Re(A)/|A|
    并给出正确形态：乘法阻尼 α(x)=min(1, sqrt(1.3·F_in/F_L))

输入：synthetic/physics/physics_metrics.json、physics_pred.npz
输出：synthetic/physics/物理约束结果.png
运行：~/anaconda3/envs/ML/bin/python scripts/16_plot_physics.py
"""
import os
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.linalg import eigh

plt.rcParams["font.sans-serif"] = ["Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "synthetic", "physics")
SRC = os.path.join(os.path.dirname(ROOT), "验证",
                   "section_start116_20p5_pass_TJA1_250km_1024pts_results.npz")
M = json.load(open(os.path.join(OUT, "physics_metrics.json")))
P = np.load(os.path.join(OUT, "physics_pred.npz"))

d = np.load(os.path.join(ROOT, "synthetic", "residual_dataset.npz"))
X, sig, H, L, N2 = d["X"], d["sig"], d["H"], d["L"], d["N2"]
NX, NS = L.shape
RHO, CAP = 1027.0, 1.3
TJA1 = int(np.argmin(np.abs(X - 151.78)))

# ---------- 逐列模态与复幅值 ----------
nz = NS - 2
phi = np.zeros((NX, NS)); c1 = np.zeros(NX)
for i in range(NX):
    dzi = float(H[i]) / (NS - 1)
    A = (np.diag(np.full(nz, 2 / dzi**2))
         + np.diag(np.full(nz - 1, -1 / dzi**2), 1)
         + np.diag(np.full(nz - 1, -1 / dzi**2), -1))
    B = np.diag(N2[i, 1:-1])
    l, V = eigh(A, B)
    c1[i] = 1 / np.sqrt(np.abs(l[0]))
    W = np.zeros(NS); W[1:-1] = V[:, 0]
    p = np.gradient(W, dzi); p /= np.sqrt((p ** 2).mean())
    phi[i] = p

S = np.load(SRC)
uc_f, zf = S["u"], S["z_out"]
Uc = np.zeros((NX, NS), complex)
for i in range(NX):
    m = zf <= float(H[i])
    ss = zf[m] / float(H[i])
    Uc[i] = (np.interp(sig, ss, np.real(uc_f[i, m]))
             + 1j * np.interp(sig, ss, np.imag(uc_f[i, m])))
a1c = np.array([np.mean(Uc[i] * phi[i]) for i in range(NX)])

F_IN = 0.5 * RHO * float(H[-1]) * float(c1[-1]) * abs(a1c[-1]) ** 2
F_L = 0.5 * RHO * H * c1 * np.abs(a1c) ** 2
ratio_L = F_L / F_IN

# ---------- 灵敏度：加性修正对 |A| 的作用 ----------
sens = np.abs(np.real(a1c)) / (np.abs(a1c) + 1e-12)

# ---------- 乘法阻尼 ----------
alpha = np.minimum(1.0, np.sqrt(CAP * F_IN / (F_L + 1e-12)))
ratio_damped = ratio_L * alpha ** 2

# 近底 |u| 的近似影响（以 TJ-A1 的 0.1915 m/s 为基准）
u_nb_tj = 0.1915
print("TJ-A1：F/F_in=%.2f，α=%.3f，近底 |u| 0.1915 → %.4f m/s"
      % (ratio_L[TJA1], alpha[TJA1], u_nb_tj * alpha[TJA1]))
print("阻尼后 F/F_in 最大 %.2f（目标 ≤%.1f）" % (ratio_damped.max(), CAP))
print("灵敏度 Re(A)/|A|：全断面均值 %.2f，TJ-A1 %.2f"
      % (sens.mean(), sens[TJA1]))
print("阻尼后与合成真值的 RMSE：%.4f（原始线性 %.4f）"
      % (np.sqrt(np.mean((alpha[:, None] * L - d["truth"]) ** 2)),
         np.sqrt(np.mean((L - d["truth"]) ** 2))))

hold = P["hold"]
names = ["L", "base", "L1", "L1+L2(w=10)"]
cols = ["#95a5a6", "#c0392b", "#1f77b4", "#2ca02c"]

fig, ax = plt.subplots(2, 2, figsize=(14.2, 9.8))

# A RMSE
a = ax[0, 0]
xpos = np.arange(len(names))
rm = [M[n]["rmse"] for n in names]
rs = [M[n]["rmse_sig"] for n in names]
a.bar(xpos - 0.19, rm, 0.36, color="#4c72b0", label="全体留出")
a.bar(xpos + 0.19, rs, 0.36, color="#dd8452", label="信号区 |ε|>0.01")
a.set_yscale("log")
a.set_xticks(xpos, names, fontsize=9)
a.set_ylabel("RMSE (m/s，对数)")
a.set_title("A L1 的平滑参数化把 RMSE 降了 4.8 倍（含平滑红利）", fontsize=12.5, loc="left")
a.legend(fontsize=9); a.grid(alpha=0.3, axis="y")

# B 净输运
a = ax[0, 1]
tr = [M[n]["transport"] for n in names]
b = a.bar(xpos, tr, color=cols)
for i, v in enumerate(tr):
    a.text(i, v + 0.01, "%.3f" % v, ha="center", fontsize=9)
a.set_xticks(xpos); a.set_xticklabels(names, fontsize=9)
a.set_ylabel("净输运比 |∫u dz| / (H·max|u|)")
a.set_title("B ψ 硬约束把净输运压到 ~0（0.305 → 0.036）", fontsize=12.5, loc="left")
a.set_ylim(0, 0.36); a.grid(alpha=0.3, axis="y")

# C 能通量沿断面
a = ax[1, 0]
a.plot(X, ratio_L, lw=2.2, color="#95a5a6", label="线性场 L")
for n, c in (("base", "#c0392b"), ("L1", "#1f77b4"), ("L1+L2(w=10)", "#2ca02c")):
    a.plot(X[hold], P[n + "_flux"], lw=1.6, color=c, label=n)
a.plot(X, ratio_damped, lw=2.2, ls="--", color="#8e44ad", label="乘法阻尼 α(x) 后")
a.axhline(CAP, color="k", ls=":", lw=1.2)
a.axvline(X[TJA1], color="#7f8c8d", ls="--", lw=1)
a.set_ylim(0, 8.2)
a.text(X[TJA1] + 3, 7.55, "TJ-A1", fontsize=9, color="#7f8c8d")
a.set_xlabel("距起点距离 (km)"); a.set_ylabel("F / F_in")
a.set_title("C 加性残差修不动能量，乘法阻尼才压到 1.3", fontsize=12.5, loc="left")
a.legend(fontsize=8.5, ncol=2); a.grid(alpha=0.3)

# D 灵敏度
a = ax[1, 1]
a.plot(X, sens, lw=2, color="#34495e", label="Re(A)/|A|（灵敏度）")
a.axhline(sens.mean(), color="#e67e22", ls="--", lw=1.2,
          label="断面均值 %.2f" % sens.mean())
a.plot([X[TJA1]], [sens[TJA1]], "o", ms=9, color="#8e44ad")
a.annotate("TJ-A1：%.2f（相位近正交）\n此处加 b 几乎不改 |A|" % sens[TJA1],
           xy=(X[TJA1], sens[TJA1]), xytext=(X[TJA1] - 60, sens[TJA1] + 0.45),
           fontsize=9.5, arrowprops=dict(arrowstyle="->", color="#8e44ad"),
           bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#8e44ad", alpha=0.85))
a.set_xlabel("距起点距离 (km)"); a.set_ylabel("Re(A) / |A|")
a.set_title("D 加性修正对能量近乎正交，这是 L2 失效的数学原因", fontsize=12.5, loc="left")
a.legend(fontsize=9, loc="lower left"); a.grid(alpha=0.3)
a.set_ylim(-0.05, 1.05)

fig.suptitle("物理约束残差网络：L1 有效、L2 需改成乘法阻尼", fontsize=16, y=0.985)
fig.text(0.5, 0.947,
         "L1：净输运 0.305→0.036，RMSE 0.0023→0.0005；"
         "L2：w 从 2 加到 50，F 只从 7.48 降到 7.19，而 RMSE 相对 base 恶化 9 倍（相对 L1 43 倍）→ 方向不对，不是权重不够。",
         ha="center", va="top", fontsize=11, color="#555")
fig.tight_layout(rect=[0, 0, 1, 0.895], h_pad=2.4, w_pad=1.8)
out = os.path.join(OUT, "物理约束结果.png")
fig.savefig(out, dpi=170, facecolor="white")

fig.canvas.draw()
r = fig.canvas.get_renderer(); inv = fig.transFigure.inverted()
bx = lambda art: art.get_window_extent(renderer=r).transformed(inv)
print("排版自检：note 下沿 %.3f / 面板标题顶 %.3f / 间距 %.3f"
      % (bx(fig.texts[1]).y0, max(bx(t).y1 for t in ax.flat), bx(fig.texts[1]).y0 - max(bx(t).y1 for t in ax.flat)))
print("已输出:", out)

np.savez(os.path.join(OUT, "damping.npz"), alpha=alpha, ratio_L=ratio_L,
         ratio_damped=ratio_damped, sens=sens, a1c=a1c)
