#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""12_plot_round2.py — S5 阻尼 PINN 第二轮尝试汇总（relL2 曲线 + DA 诊断）。"""
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["Arial Unicode MS", "PingFang SC", "Heiti SC", "STHeiti"]
plt.rcParams["axes.unicode_minus"] = False

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
DOCS = os.path.join(HERE, "docs")


def parse_log(name):
    p = os.path.join(RES, name)
    if not os.path.exists(p):
        return None
    it, rl = [], []
    for ln in open(p, errors="ignore"):
        m = re.match(r"\[\s*(\d+)\].*relL2=([\d.]+)", ln)
        if m:
            it.append(int(m.group(1))); rl.append(float(m.group(2)))
    return np.array(it), np.array(rl)


fig, ax = plt.subplots(1, 2, figsize=(13, 4.8))

a = ax[0]
for fn, lab in [("pinn_damped_S5_e10_diffmask.log", "Z坐标, 4000步schedule (0.758)"),
                ("pinn_damped_S5_e10_dm15k.log", "Z坐标, 15000步schedule (0.615@4000→跳0.78)"),
                ("pinn_damped_sigma_S5_e10.log", "σ=z/H坐标, 归一化残差 (0.864@2500)"),
                ("pinn_damped_S5_e05.log", "Z坐标, eps=0.05 (0.894@3000)"),
                ("pinn_damped_S5_e10_da64.log", "Z坐标+64监督点 wd=1 (0.620)"),
                ("pinn_damped_S5_e10_da64_wd10.log", "Z坐标+64监督点 wd=10 (0.570)")]:
    r = parse_log(fn)
    if r is not None:
        a.plot(r[0], r[1], marker=".", ms=4, lw=1.5, label=lab)
a.set_title("S5 阻尼 PINN 第二轮：relL2 vs 步数")
a.set_xlabel("Adam 步数"); a.set_ylabel("relL2 vs FD 参考解")
a.legend(fontsize=7, loc="upper right"); a.grid(alpha=0.3)

b = ax[1]
d = np.load(os.path.join(RES, "fd_damped_S5_e10.npz"))
p = np.load(os.path.join(RES, "pinn_damped_S5_e10_da64_wd10.npz"))
psi = d["psi"]; ii, kk = p["ii"], p["kk"]
tr = psi[ii, kk]; pr = p["pred"]
blocks = np.arange(0, 80, 10)
tt = [np.sqrt(np.mean(np.abs(tr[(ii >= i0) & (ii < i0 + 10)]) ** 2)) for i0 in blocks]
pp = [np.sqrt(np.mean(np.abs(pr[(ii >= i0) & (ii < i0 + 10)]) ** 2)) for i0 in blocks]
b.plot(blocks, tt, "o-", lw=2, label="FD 真值 |psi| rms")
b.plot(blocks, pp, "s--", lw=2, label="PINN (DA64, wd=10) |psi| rms")
b.set_title("误差诊断：预测幅值沿 x 衰减过快")
b.set_xlabel("x 网格列（深→浅）"); b.set_ylabel("|psi| rms（每 10 列）")
b.legend(fontsize=8); b.grid(alpha=0.3)

plt.tight_layout()
out = os.path.join(DOCS, "fig_damped_round2.png")
plt.savefig(out, dpi=150)
print("saved", out)