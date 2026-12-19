#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""23_plot_round6.py — 第 6 轮（预条件残差 PINN）汇总图 fig_damped_round6.png（2×2）."""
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

runs = [("none", "none 0.9476"), ("jac", "jac 0.9836"), ("ilu", "ilu drop1e-2 109.5"),
        ("exact", "exact 0.0349"), ("ilu4", "ilu drop1e-4 0.0405")]
cols = {"none": "tab:gray", "jac": "tab:orange", "ilu": "tab:red",
        "exact": "tab:blue", "ilu4": "tab:green"}


def parse(tag):
    f = os.path.join(RES, f"pinn_pre_{tag}_S5_e10.log")
    st, L, rl = [], [], []
    for line in open(f):
        m = re.match(r"\[\s*(\d+)\]\s+L=([0-9.eE+-]+)\s+relL2=([0-9.eE+-]+)", line)
        if m:
            st.append(int(m.group(1))); L.append(float(m.group(2))); rl.append(float(m.group(3)))
    return np.array(st), np.array(L), np.array(rl)


fig, ax = plt.subplots(2, 2, figsize=(13, 9))
a = ax[0, 0]
for tag, lab in runs:
    st, L, rl = parse(tag)
    a.plot(st, np.log10(np.maximum(rl, 1e-4)), color=cols[tag], label=lab)
a.axhline(np.log10(0.05), color="k", ls="--", lw=1)
a.text(50, np.log10(0.05) + 0.08, "target 0.05", fontsize=9)
a.set_xlabel("step"); a.set_ylabel("log10 relL2")
a.set_title("(a) relL2: 预条件残差 PINN（S5, eps=0.1）")
a.legend(fontsize=8); a.grid(alpha=0.3)

a = ax[0, 1]
for tag, lab in runs:
    st, L, rl = parse(tag)
    a.plot(st, np.log10(L / L[0]), color=cols[tag], label=tag)
a.set_xlabel("step"); a.set_ylabel("log10 (L / L0)")
a.set_title("(b) 预条件残差 loss（归一化）")
a.legend(fontsize=8); a.grid(alpha=0.3)

a = ax[1, 0]
names = ["none", "jac", "ilu\ndrop1e-2", "ilu\ndrop1e-4", "exact"]
vals = [0.9476, 0.9836, 109.51, 0.0405, 0.0349]
colors = [cols["none"], cols["jac"], cols["ilu"], cols["ilu4"], cols["exact"]]
b = a.bar(names, np.log10(vals), color=colors)
for bi, v in zip(b, vals):
    a.text(bi.get_x() + bi.get_width() / 2, np.log10(v) + 0.05,
           f"{v:.4g}", ha="center", fontsize=9)
a.axhline(np.log10(0.05), color="k", ls="--", lw=1)
a.set_ylabel("log10 (final relL2)")
a.set_title("(c) 最终 relL2（3000–4000 步）")
a.grid(alpha=0.3, axis="y")

# (d) 逐列 |ψ| rms：truth vs ilu4 vs ilu(drop1e-2)
d = np.load(os.path.join(RES, "fd_damped_S5_e10.npz"))
NX, NZ = d["wet"].shape
wet = d["wet"]; kbot = d["kbot"]
truth = d["psi"]
xc = d["xc"]


def col_rms(pred, ii, kk, n):
    """把 pred 放回网格 (NX,NZ) 后按 x 列求 rms。"""
    g = np.zeros((NX, NZ), complex)
    g[ii, kk] = pred
    g[0, :kbot[0] + 1] = d["phi"][:kbot[0] + 1]
    out = []
    for i in range(NX):
        v = g[i, :kbot[i] + 1]
        out.append(np.sqrt(np.mean(np.abs(v) ** 2)))
    return np.array(out)


a = ax[1, 1]
a.plot(xc / 1e3, np.log10(np.array([np.sqrt(np.mean(np.abs(truth[i, :kbot[i] + 1]) ** 2)) for i in range(NX)])),
       "k-", lw=2, label="FD truth")
for tag, c in [("ilu4", "tab:green"), ("exact", "tab:blue"), ("ilu", "tab:red")]:
    z = np.load(os.path.join(RES, f"pinn_pre_{tag}_S5_e10.npz"))
    v = col_rms(z["pred"].astype(complex), z["ii"], z["kk"], 0)
    a.plot(xc / 1e3, np.log10(np.maximum(v, 1e-6)), color=c,
           label=f"{tag} relL2={float(z['rel']):.3f}")
a.set_xlabel("x [km]"); a.set_ylabel("log10 rms|ψ| over depth (per column)")
a.set_title("(d) 逐列 |ψ| rms：真值 vs 预条件解")
a.legend(fontsize=8); a.grid(alpha=0.3)

plt.tight_layout()
out = os.path.join(DOC, "fig_damped_round6.png")
plt.savefig(out, dpi=140)
print("saved", out)