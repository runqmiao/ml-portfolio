#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
12_plot_time.py —— 时间维 + 二倍频频域监督结果四联图
A M2 周期内时序：线性解 / 真值 / 网络（看到波形变陡与二倍频）
B M4 振幅沿断面：真值 / 网络（频域监督）/ 单系数基线
C M4 相位误差随断面：常规 MSE vs 频域监督
D 修正项 RMSE 柱状：B0 / B1 / 常规 MSE / 频域监督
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
d1 = np.load(os.path.join(SYN, "time_dim", "time_pred.npz"))
d2 = np.load(os.path.join(SYN, "time_dim_spectral", "time_pred_spectral.npz"))
m1 = json.load(open(os.path.join(SYN, "time_dim", "time_metrics.json")))
m2 = json.load(open(os.path.join(SYN, "time_dim_spectral", "time_metrics_spectral.json")))
X, phase = d2["X"], d2["phase"]
m_te = d2["m_te"].astype(bool)
u_lin, eps, eps_nn2 = d2["u_lin"], d2["eps"], d2["eps_nn"]

fig, ax = plt.subplots(2, 2, figsize=(14.5, 9.8))

# A 时序
a = ax[0, 0]
cand = np.where(m_te)[0]
col = cand[np.argmin(np.abs(X[cand] - 135))]
sig = d2["sig"]
lvl = int(np.argmax(np.abs(eps[col]).max(axis=1)))
lin = u_lin[col, lvl, :]
tru = lin + eps[col, lvl, :]
prd = lin + eps_nn2[cand.tolist().index(col), :, lvl]
hours = phase / (2 * np.pi) * 12.42
a.plot(hours, lin, color="#2c3e50", lw=1.8, ls="--", label="CELT 线性解")
a.plot(hours, tru, color="#c0392b", lw=2.4, label="非线性真值（含 M4）")
a.plot(hours, prd, color="#2980b9", lw=2.0, label="网络预测（频域监督）")
a.set_xlabel("M2 周期内时间 (h)"); a.set_ylabel("u (m/s)")
a.set_title("A x≈%.0f km、σ=%.2f 处一个潮周期" % (X[col], sig[lvl]), fontsize=13, loc="left")
a.legend(fontsize=9.5); a.grid(alpha=0.3)

# B M4 振幅沿断面
a = ax[0, 1]
A4t2, A4p2, A4b2 = d2["A4_true"], d2["A4_pred"], d2["A4_b1"]
at = np.abs(A4t2).max(axis=1)
ap = np.abs(A4p2).max(axis=1)
ab = np.abs(A4b2).max(axis=1)
a.plot(X[m_te], at, "-", color="#c0392b", lw=2.2, label="真值 M4 振幅")
a.plot(X[m_te], ap, "o", ms=3.6, color="#2980b9", label="网络（频域监督）")
a.plot(X[m_te], ab, "-", color="#27ae60", lw=1.2, label="单系数基线（无 M4）")
a.set_xlabel("沿断面 x (km)"); a.set_ylabel("M4 振幅 (m/s)")
a.set_title("B M4 振幅：网络恢复到 %.0f%% 误差，单系数基线为 0" % (100 * m2["M4"]["amp_err_rel"]),
            fontsize=13, loc="left")
a.legend(fontsize=9.5); a.grid(alpha=0.3)

# C 相位误差随断面
a = ax[1, 0]
def pem(d):
    A4t, A4p = d["A4_true"], d["A4_pred"]
    j = np.abs(A4t).argmax(axis=1); rows = np.arange(A4t.shape[0])
    return np.degrees(np.abs(np.angle(A4p[rows, j] * np.conj(A4t[rows, j])))), np.abs(A4t)[rows, j]
ph1, at1 = pem(d1); ph2, at2 = pem(d2)
sel = at2 > 0.3 * at2.max()
a.scatter(X[m_te][sel], ph1[sel], s=26, color="#e74c3c", alpha=0.75, label="常规 MSE（均值 %.0f°）" % m1["M4"]["phase_err_absdeg_mean"])
a.scatter(X[m_te][sel], ph2[sel], s=26, color="#2980b9", alpha=0.85, label="频域监督（均值 %.0f°）" % m2["M4"]["phase_err_absdeg_mean"])
a.axhline(45, ls="--", color="#7f8c8d", lw=1.2)
a.annotate("45° 参考线", xy=(X[m_te].min() + 5, 46), fontsize=9.5, color="#7f8c8d")
a.set_xlabel("沿断面 x (km)"); a.set_ylabel("M4 相位误差 (°)")
a.set_title("C 二倍频相位：频域监督把误差从 %.0f° 降到 %.0f°"
            % (m1["M4"]["phase_err_absdeg_mean"], m2["M4"]["phase_err_absdeg_mean"]),
            fontsize=13, loc="left")
a.legend(fontsize=9.5); a.grid(alpha=0.3)

# D RMSE 柱状
a = ax[1, 1]
names = ["B0 零修正", "B1 单系数", "NN 常规 MSE", "NN 频域监督"]
vals = [m2["corr_B0"], m2["corr_B1"], m1["corr_NN"], m2["corr_NN"]]
cols = ["#95a5a6", "#27ae60", "#e67e22", "#2980b9"]
bars = a.bar(names, vals, color=cols)
for b, v in zip(bars, vals):
    a.text(b.get_x() + b.get_width() / 2, v + 0.00015, "%.4f" % v, ha="center", fontsize=10)
a.set_ylabel("修正项 RMSE (m/s)")
a.set_title("D 修正项误差：频域监督降 %.1f%%（相对零基线）" % (100 * m2["gain_vs_B0"]),
            fontsize=13, loc="left")
a.grid(alpha=0.3, axis="y")

fig.suptitle("CELT + 残差网络 · 加时间维后的频域检验（合成真值，非真实观测）", fontsize=16, y=0.985)
fig.text(0.5, 0.947,
         "同频修正 RMSE %.4f → %.4f m/s（降 %.1f%%）；二倍频振幅误差 %.1f%%、相位误差 %.1f°"
         % (m2["corr_B0"], m2["corr_NN"], 100 * m2["gain_vs_B0"],
            100 * m2["M4"]["amp_err_rel"], m2["M4"]["phase_err_absdeg_mean"]),
         ha="center", va="top", fontsize=11.5, color="#555")
fig.tight_layout(rect=[0, 0, 1, 0.895])
out = os.path.join(SYN, "时间维_频域检验.png")
fig.savefig(out, dpi=170, facecolor="white")

fig.canvas.draw()
r = fig.canvas.get_renderer(); inv = fig.transFigure.inverted()
def box(art):
    b = art.get_window_extent(renderer=r).transformed(inv)
    return b.y0, b.y1
note, sup = box(fig.texts[1]), box(fig.texts[0])
top_ax = max(box(a.title)[1] for a in ax.flat)
print("排版自检：副标题 %.3f–%.3f，面板标题顶 %.3f，间距 %.3f" % (note[0], note[1], top_ax, note[0] - top_ax))
print("已输出:", out)
