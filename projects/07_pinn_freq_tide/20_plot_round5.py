#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""20_plot_round5.py — 第 5 轮汇总图（离散残差 PINN）。

2×2: (a) 4 条 relL2 log10 曲线 (b) pde loss log10 (c) 逐列 |ψ| rms 对比
     (d) 相对离散残差 vs relL2 散点（truth / sup / 各 run）
"""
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
DOCS = os.path.join(HERE, "docs")

RUNS = [
    ("pinn_disc_S5_e10", "从头训练 wb=100", "#1f77b4"),
    ("pinn_disc_S5_e10_wb10", "从头 wb=10, 12k 步", "#ff7f0e"),
    ("pinn_disc_warm", "warm: 监督(x4z2, 符号反)", "#2ca02c"),
    ("pinn_disc_fromsup5", "warm: 监督 S5 (0.036)", "#d62728"),
]


def parse(tag):
    p = os.path.join(RES, tag + ".log")
    it, pde, rel = [], [], []
    for line in open(p):
        m = re.match(r"\[\s*(\d+)\] loss=.*pde=([\d.eE+-]+).*relL2=([\d.]+)", line)
        if m:
            it.append(int(m.group(1))); pde.append(float(m.group(2))); rel.append(float(m.group(3)))
    return np.array(it), np.array(pde), np.array(rel)


def main():
    d = np.load(os.path.join(RES, "fd_damped_S5_e10.npz"))
    wet = d["wet"]; ii_all, kk_all = np.where(wet); keep = ii_all >= 1
    ii, kk = ii_all[keep], kk_all[keep]
    truth = d["psi"][ii, kk]

    def col_rms(p):
        out = []
        for i in range(1, 83):
            m = ii == i
            out.append(np.sqrt(np.mean(np.abs(p[m]) ** 2)))
        return np.array(out)

    fig, ax = plt.subplots(2, 2, figsize=(13, 9))

    # (a)(b)
    for tag, lab, c in RUNS:
        it, pde, rel = parse(tag)
        ax[0, 0].plot(it, np.log10(rel), "-o", ms=3, color=c, label=lab)
        ax[0, 1].plot(it, np.log10(pde), "-", color=c, label=lab)
    ax[0, 0].axhline(np.log10(0.05), ls=":", c="k")
    ax[0, 0].text(100, np.log10(0.05) + 0.1, "target 0.05", fontsize=8)
    ax[0, 0].set_xlabel("step"); ax[0, 0].set_ylabel("log10 relL2")
    ax[0, 0].set_title("(a) relL2 vs step（离散残差 PINN）")
    ax[0, 0].legend(fontsize=8); ax[0, 0].grid(alpha=0.3)
    ax[0, 1].set_xlabel("step"); ax[0, 1].set_ylabel("log10 pde loss")
    ax[0, 1].set_title("(b) 离散残差 pde loss")
    ax[0, 1].grid(alpha=0.3)

    # (c)
    xc = np.arange(1, 83)
    ax[1, 0].plot(xc, col_rms(truth), "k-", label="FD truth")
    for tag, lab, c in [("pinn_disc_S5_e10", "从头 (relL2 2.15)", "#1f77b4"),
                        ("pinn_disc_fromsup5", "warm-sup (relL2 0.59)", "#d62728")]:
        r = np.load(os.path.join(RES, tag + ".npz"))
        ax[1, 0].plot(xc, col_rms(r["pred"]), c, label=lab)
    ax[1, 0].set_xlabel("column i"); ax[1, 0].set_ylabel("rms |ψ| per column")
    ax[1, 0].set_title("(c) 退化解 vs 真值：逐列 |ψ|")
    ax[1, 0].legend(fontsize=8); ax[1, 0].grid(alpha=0.3)

    # (d) 相对离散残差 vs relL2
    pts = [("sup S5", 3.00e-3, 0.036, "green"),
           ("fromsup5", 2.48e-3, 0.589, "#d62728"),
           ("fromscratch", 1.22e-3, 2.146, "#1f77b4"),
           ("wb10", 9.30e-4, 2.024, "#ff7f0e"),
           ("warm-sup-x4z2", 2.04e-3, 1.644, "#2ca02c")]
    for lab, x, y, c in pts:
        if x > 0:
            ax[1, 1].plot(np.log10(x), np.log10(y), "o", color=c)
            ax[1, 1].annotate(lab, (np.log10(x), np.log10(y)), textcoords="offset points",
                              xytext=(4, 4), fontsize=8)
    ax[1, 1].text(0.03, 0.04, "σ_min=1.9e-4, σ_max=4.1 → cond≈2.1e4\n"
                  "truth: relres=5e-16, relL2=0\n"
                  "同一 relres≈1e-3 → relL2 可从 0.036 到 2.15",
                  transform=ax[1, 1].transAxes, va="bottom", fontsize=8,
                  bbox=dict(fc="white", ec="0.7", alpha=0.8))
    ax[1, 1].set_xlabel("log10 相对离散残差 ||R||/||ψ||")
    ax[1, 1].set_ylabel("log10 relL2")
    ax[1, 1].set_title("(d) 残差小 ≠ 解对：cond≈2.1e4")
    ax[1, 1].grid(alpha=0.3)

    plt.tight_layout()
    out = os.path.join(DOCS, "fig_damped_round5.png")
    plt.savefig(out, dpi=150)
    print("saved", out)


if __name__ == "__main__":
    main()