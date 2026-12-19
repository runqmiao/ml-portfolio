#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""25_plot_round7.py — 第 7 轮（时域/初值问题路线）汇总图 fig_damped_round7.png."""
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Arial Unicode MS", "Hiragino Sans GB", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
DOC = os.path.join(HERE, "docs")

zt = np.load(os.path.join(RES, "td_fd_S5_e10_noramp.npz"))
pf, pt, ii, kk = zt["psi_freq"], zt["psi_t"], zt["ii"], zt["kk"]
NX = int(ii.max()) + 2


def col_rms(amp):
    out = []
    for i in range(1, NX - 1):
        m = ii == i
        if m.sum():
            out.append(np.sqrt(np.mean(np.abs(amp[m]) ** 2)))
    return np.array(out)


fig, ax = plt.subplots(2, 2, figsize=(13, 9))

# (a) 时域 FD 校验
a = ax[0, 0]
a.plot(np.arange(1, NX - 1), np.log10(col_rms(pf) + 1e-12), "k-", lw=2, label="频域 Dirichlet 解 |Ψ_freq|")
a.plot(np.arange(1, NX - 1), np.log10(col_rms(pt) + 1e-12), "r--", lw=1.5,
       label="时域 FD 末周期复振幅 |Ψ_t|")
a.set_xlabel("x 格点 i"); a.set_ylabel("log10 逐列 rms |Ψ|")
a.set_title("(a) 时域 FD 参考解校验：relL2 = 0.0046")
a.legend(fontsize=8); a.grid(alpha=0.3)

# (b) 时域 PINN 三种变体的 relL2 轨迹
a = ax[0, 1]
v1_s = [0, 250, 500, 750, 1000, 1250, 1500, 1750, 2000, 2250, 2500, 2750, 2999]
v1_r = [0.9957, 0.9997, 0.9995, 0.9982, 0.9987, 1.0001, 1.0015, 1.0023, 1.0033,
        1.0020, 1.0020, 1.0016, 1.0017]
bc_s = [0, 500, 1000, 1500, 2000, 2500, 3000, 3500, 4000, 4500, 4999]
bc_r = [1.0085, 1.0312, 1.0058, 0.9913, 0.9821, 0.9765, 0.9737, 0.9711, 0.9696, 0.9694, 0.9693]
ca_s = [0, 250, 500, 750, 1000, 1250, 1500, 1750, 2000, 2250, 2500, 2750, 2999]
ca_r = [1.0087, 1.1241, 1.0388, 1.0251, 1.0191, 1.0120, 1.0068, 1.0028, 1.0008,
        0.9989, 0.9979, 0.9973, 0.9974]
a.plot(v1_s, v1_r, "tab:gray", label="强迫项形式（v1，3000 步）")
a.plot(bc_s, bc_r, "tab:blue", label="BC penalty（5000 步）")
a.plot(ca_s, ca_r, "tab:red", label="BC penalty + 因果权重（3000 步）")
a.axhline(1.0, color="k", ls=":", lw=1)
a.set_ylim(0.9, 1.15); a.set_xlabel("step"); a.set_ylabel("relL2")
a.set_title("(b) 时域 PINN：三种写法都塌缩在 relL2≈1")
a.legend(fontsize=8); a.grid(alpha=0.3)

# (c) 边界层诊断
a = ax[1, 0]
z = np.load(os.path.join(RES, "tmp_tdp4.npz"))
amp = z["amp"]; zii = z["ii"]; zkk = z["kk"]
colp = []
for i in range(1, NX - 1):
    m = zii == i
    colp.append(np.sqrt(np.mean(np.abs(amp[m]) ** 2)) if m.sum() else np.nan)
a.plot(np.arange(1, NX - 1), np.log10(col_rms(pt) + 1e-12), "k-", lw=2, label="真值")
a.plot(np.arange(1, NX - 1), np.log10(np.array(colp) + 1e-12), "tab:blue",
       label="BC penalty 预测（relL2=0.969）")
a.set_xlabel("x 格点 i"); a.set_ylabel("log10 逐列 rms |Ψ|")
a.set_title("(c) 塌缩成边界薄层：只有 x=0 附近几列非零")
a.legend(fontsize=8); a.grid(alpha=0.3)

# (d) 归一化残差（loss）对比
a = ax[1, 1]
names = ["真值\n(时间差分下界)", "BC penalty\n5000 步", "BC+因果\n3000 步"]
vals = [0.0074, 0.0226, 0.0420]
b = a.bar(names, vals, color=["k", "tab:blue", "tab:red"])
for bi, v in zip(b, vals):
    a.text(bi.get_x() + bi.get_width() / 2, v * 1.03, f"{v:.4f}", ha="center", fontsize=9)
a.set_ylabel("归一化残差 loss / scale0")
a.set_title("(d) 真值下界 0.0074 vs PINN 0.02–0.04：残差已同量级、解仍是错的")
a.grid(alpha=0.3, axis="y")

plt.tight_layout()
out = os.path.join(DOC, "fig_damped_round7.png")
plt.savefig(out, dpi=140)
print("saved", out)