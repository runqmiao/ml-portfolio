#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""10_plot_damped_attempts.py — 阻尼复频率 PINN 尝试汇总图（2×2）。"""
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


fig, ax = plt.subplots(2, 2, figsize=(12, 8.6))

# (a) flat
a = ax[0, 0]
r1 = parse_log("pinn_damped_flat_e01.log")
a.plot(r1[0], r1[1], "o-", lw=2, label="阻尼复频率 (eps=0.1)")
a.axhline(0.9519, color="gray", ls="--", lw=1.5, label="无阻尼 (1500步, relL2=0.95)")
a.axhline(0.2111, color="tab:green", ls=":", lw=1.5, label="无阻尼+相位包络 (0.21)")
a.set_title("(a) 平板解析解：阻尼把 PINN 打通")
a.set_xlabel("Adam 步数"); a.set_ylabel("relL2 vs 解析解")
a.legend(fontsize=8); a.grid(alpha=0.3)

# (b) S5 attempts
b = ax[0, 1]
for fn, lab, st in [("pinn_damped_S5_e10.log", "阻尼, kx=6,kz=6", "-"),
                    ("pinn_damped_S5_e10_k12z24.log", "阻尼, kx=12,kz=24", "-"),
                    ("pinn_damped_env_S5_e10.log", "阻尼+包络(常数mask)", "-"),
                    ("pinn_damped_S5_e10_diffmask.log", "阻尼+可微mask", "-"),
                    ("pinn_damped_env_S5_e10_diffmask.log", "阻尼+包络+可微mask", "-")]:
    r = parse_log(fn)
    if r is not None:
        b.plot(r[0], r[1], st, marker="o", ms=3, lw=1.6, label=lab)
b.set_title("(b) S5 断面（新，非S7）：修 mask 求导后开始单调下降")
b.set_xlabel("Adam 步数"); b.set_ylabel("relL2 vs FD 参考解")
b.legend(fontsize=7.5); b.grid(alpha=0.3)

# (c) S5 FD |psi| field
c = ax[1, 0]
d = np.load(os.path.join(RES, "fd_damped_S5_e10.npz"))
psi = np.abs(d["psi"]).T          # (NZ, NX)
wet = d["wet"].T
m = np.where(wet, psi, np.nan)
c.pcolormesh(np.arange(83), np.arange(200), m, shading="auto", cmap="viridis")
c.invert_yaxis()
c.set_title("(c) S5 阻尼 FD 参考解 |psi|（真值靶子）")
c.set_xlabel("x 网格列 i (深→浅)"); c.set_ylabel("z 层 k (顶→底)")

# (d) diffmask pred vs truth along x (max over z)
e = ax[1, 1]
pd = np.load(os.path.join(RES, "pinn_damped_S5_e10_diffmask.npz"))
ii, kk, pr = pd["ii"], pd["kk"], pd["pred"]
tr = d["psi"][ii, kk]
rx = np.bincount(ii, weights=pr.real, minlength=83) / np.maximum(np.bincount(ii, minlength=83), 1)
tx = np.bincount(ii, weights=tr.real, minlength=83) / np.maximum(np.bincount(ii, minlength=83), 1)
e.plot(tx / np.abs(tx).max(), lw=2, label="FD 真值")
e.plot(rx / np.abs(rx).max(), lw=1.6, ls="--", label="PINN (可微mask, 4000步)")
e.set_title("(d) S5：列平均 Re(psi) 剖面对比（relL2=0.76 仍未收）")
e.set_xlabel("x 网格列 i"); e.set_ylabel("列平均 Re(psi)（归一）")
e.legend(fontsize=8); e.grid(alpha=0.3)

plt.tight_layout()
out = os.path.join(DOCS, "fig_damped_attempts.png")
plt.savefig(out, dpi=150)
print("saved", out)