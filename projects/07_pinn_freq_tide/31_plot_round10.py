#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""31_plot_round10.py — 第 10 轮（ε→0 + mask 归一化）汇总图 fig_damped_round10.png."""
import os
import re

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Arial Unicode MS", "Hiragino Sans GB", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
DOC = os.path.join(HERE, "docs")


def parse(fn):
    s, r = [], []
    with open(fn) as f:
        for line in f:
            m = re.match(r"\[\s*(\d+)\]\s+L=\S+\s+relL2=([0-9.]+)", line)
            if m:
                s.append(int(m.group(1))); r.append(float(m.group(2)))
    return np.array(s), np.array(r)


def percol(tag, eps):
    z = np.load(os.path.join(RES, tag + ".npz"))
    p = z["pred"].astype(complex); ii = z["ii"]
    d = np.load(os.path.join(RES, "fd_damped_S5_e%02d.npz" % round(eps * 100)))
    tr = d["psi"][ii, z["kk"]]
    NX = int(ii.max()) + 1
    e = np.zeros(NX); t = np.zeros(NX)
    np.add.at(e, ii, np.abs(p - tr) ** 2); np.add.at(t, ii, np.abs(tr) ** 2)
    return np.sqrt(e / np.maximum(t, 1e-30))


fig, ax = plt.subplots(2, 2, figsize=(13, 9))

# (a) ε=0.02 四种写法
a = ax[0, 0]
for fn, c, ls, lab in [
    ("pinn_pre_ilu_S5_e02.log", "tab:gray", "-", "旧 mask, kx=6,kz=6 → 0.0547"),
    ("pinn_pre_exact_S5_e02.log", "tab:orange", "--", "旧 mask, exact → 0.0546"),
    ("pinn_pre_ilu_S5_e02_kz16.log", "tab:purple", ":", "旧 mask, kx=8,kz=16 → 0.0545"),
    ("pinn_pre_ilu_S5_e02_masknorm.log", "tab:green", "-", "mask 归一化 → 0.0234")]:
    s, r = parse(os.path.join(RES, fn))
    a.plot(s, np.log10(r), c, ls=ls, label=lab)
a.axhline(np.log10(0.05), color="k", ls="--", lw=1)
a.set_xlabel("step"); a.set_ylabel("log10 relL2")
a.set_title("(a) ε=0.02：加 Fourier 特征没用，卡在浅水端；\n mask 归一化才把误差打下来")
a.legend(fontsize=7.5); a.grid(alpha=0.3)

# (b) 逐列相对误差：旧 mask vs masknorm (ε=0.02)
a = ax[0, 1]
r0 = percol("pinn_pre_ilu_S5_e02", 0.02)
r1 = percol("pinn_pre_ilu_S5_e02_masknorm", 0.02)
a.plot(np.arange(len(r0)), r0, "tab:gray", label="旧 mask")
a.plot(np.arange(len(r1)), r1, "tab:green", label="mask 归一化")
a.set_xlabel("column index i (x 从深到浅)")
a.set_ylabel("逐列 relL2")
a.set_title("(b) 误差集中在浅水端最后 10 列；mask 归一化后全断面拉平")
a.legend(fontsize=8); a.grid(alpha=0.3)

# (c) ε=0（无阻尼）
a = ax[1, 0]
for fn, c, ls, lab in [
    ("pinn_pre_ilu_S5_e00_masknorm.log", "tab:green", "-", "ILU, masknorm, 12000 步 → 0.0613"),
    ("pinn_pre_exact_S5_e00_masknorm.log", "tab:blue", "--", "exact, masknorm, 12000 步 → 0.0546"),
    ("pinn_pre_ilu_S5_e00_masknorm_30k.log", "tab:red", "-", "ILU, masknorm, 30000 步 → 0.0329")]:
    s, r = parse(os.path.join(RES, fn))
    a.plot(s, np.log10(r), c, ls=ls, label=lab)
a.axhline(np.log10(0.05), color="k", ls="--", lw=1)
a.set_xlabel("step"); a.set_ylabel("log10 relL2")
a.set_title("(c) ε=0（无阻尼）：30000 步也过线")
a.legend(fontsize=8); a.grid(alpha=0.3)

# (d) masknorm 结果汇总
a = ax[1, 1]
names = ["ε=0.1\n3000 步", "ε=0.05\n12000 步", "ε=0.02\n12000 步", "ε=0\n30000 步"]
new = [0.0208, 0.0171, 0.0234, 0.0329]
old = [0.0405, 0.0349, 0.0547, np.nan]
x = np.arange(4); w = 0.38
b1 = a.bar(x - w / 2, old, w, color="tab:gray", label="旧 mask")
b2 = a.bar(x + w / 2, new, w, color="tab:green", label="mask 归一化")
for xi, v in zip(x - w / 2, old):
    if np.isfinite(v):
        a.text(xi, v + 0.0008, f"{v:.4f}", ha="center", fontsize=8)
    else:
        a.text(xi, 0.002, "未跑", ha="center", fontsize=8, color="gray")
for xi, v in zip(x + w / 2, new):
    a.text(xi, v + 0.0008, f"{v:.4f}", ha="center", fontsize=8)
a.axhline(0.05, color="k", ls="--", lw=1)
a.set_xticks(x); a.set_xticklabels(names)
a.set_ylabel("final relL2")
a.set_title("(d) S5 入射模型：mask 归一化把四个 ε 全部拉到 0.05 以下")
a.legend(fontsize=8); a.grid(alpha=0.3, axis="y")

plt.tight_layout()
out = os.path.join(DOC, "fig_damped_round10.png")
plt.savefig(out, dpi=140)
print("saved", out)