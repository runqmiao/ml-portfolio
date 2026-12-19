#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""40_plot_inversion.py — 可微 PINN 反演层结缩放 γ（S5，ε=0.1）汇总图 docs/fig_inversion_gamma.png（2×2）。

数据: results/inv_g07_s12000.npz / inv_g13_s12000.npz / inv_fixed_g07_s4000.npz / inv_fixed_g10_s4000.npz
(a) γ vs step（从 0.7 / 1.3 两个初值出发）
(b) 场误差 relL2 vs step（反演两条 + 固定 γ=0.7（错）/ γ=1.0（对）对照）
(c) 最终预测 |ψ| vs 观测 |ψ|（全部湿未知点；橙=实际喂给网络的 5% 观测点）
(d) 沿 x 的 |ψ| 剖面（取能量最大的深度行）：真值 vs 反演预测
"""
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Arial Unicode MS", "Hiragino Sans GB", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
DOCS = os.path.join(HERE, "docs")


def load(tag):
    return np.load(os.path.join(RES, tag + ".npz"))


def main():
    g07 = load("inv_g07_s12000"); g13 = load("inv_g13_s12000")
    f07 = load("inv_fixed_g07_s4000"); f10 = load("inv_fixed_g10_s4000")
    for nm, z in [("g07", g07), ("g13", g13), ("fix07", f07), ("fix10", f10)]:
        h = z["hist"]; print(nm, "final gamma", float(z["gamma_final"]), "relL2", float(h[-1, 4]), "Lobs", float(h[-1, 3]))
    print("obs count", len(g07["obs_sel"]))

    fig, axs = plt.subplots(2, 2, figsize=(13, 10))

    # (a) gamma
    ax = axs[0, 0]
    for z, c, lb in [(g07, "#1f77b4", "γ0=0.70"), (g13, "#d62728", "γ0=1.30")]:
        h = z["hist"]
        ax.plot(h[:, 0], h[:, 1], color=c, lw=1.8, label=f"{lb} → {float(z['gamma_final']):.4f}")
    ax.axhline(1.0, color="k", ls="--", lw=1, label="真值 γ=1")
    ax.set_xlabel("step"); ax.set_ylabel("γ（N² 缩放）")
    ax.set_title("(a) 反演：γ 从 0.7 / 1.3 收敛到 ≈1")
    ax.grid(alpha=0.3); ax.legend(fontsize=9)

    # (b) relL2
    ax = axs[0, 1]
    for z, c, ls, lb in [(g07, "#1f77b4", "-", "反演 γ0=0.7"),
                         (g13, "#d62728", "-", "反演 γ0=1.3"),
                         (f07, "#7f7f7f", "--", "固定 γ=0.7（错）"),
                         (f10, "#2ca02c", "--", "固定 γ=1.0（对）")]:
        h = z["hist"]
        ax.plot(h[:, 0], h[:, 4], color=c, ls=ls, lw=1.6, label=lb)
    ax.set_xlabel("step"); ax.set_ylabel("relL2（对真值场）")
    ax.set_title("(b) 场误差：反演 vs 固定 γ 对照")
    ax.grid(alpha=0.3); ax.legend(fontsize=9)
    ax.set_ylim(0, 1.05)

    # (c) scatter |pred| vs |obs|
    ax = axs[1, 0]
    ids = g07["ids"]; ii, kk = ids[:, 0], ids[:, 1]
    obs_v = g07["psi_obs"][ii, kk]
    pred = g07["psi"].astype(np.complex128)
    sel = g07["obs_sel"]
    msk = np.ones(len(ids), bool); msk[sel] = False
    ax.scatter(np.abs(obs_v[msk]), np.abs(pred[msk]), s=5, c="#1f77b4", alpha=0.35, label="未观测点（PDE 补出）")
    ax.scatter(np.abs(obs_v[sel]), np.abs(pred[sel]), s=14, c="#ff7f0e", label="5% 观测点（训练用）")
    lim = np.abs(obs_v).max() * 1.05
    ax.plot([0, lim], [0, lim], "k--", lw=1)
    ax.set_xlim(0, lim); ax.set_ylim(0, lim)
    ax.set_xlabel("|ψ 观测|（真值）"); ax.set_ylabel("|ψ PINN 预测|")
    ax.set_title("(c) 最终场 |ψ|：预测 vs 真值（γ0=0.7 反演结果）")
    ax.legend(fontsize=9); ax.grid(alpha=0.3)

    # (d) profile
    ax = axs[1, 1]
    truth = g07["psi_obs"].astype(np.complex128)
    k0 = int(np.argmax(np.abs(truth).sum(0)))
    xc = np.load(os.path.join(RES, "fd_damped_S5_e10.npz"))["xc"] / 1000.0
    pred2d = np.zeros_like(truth); pred2d[ii, kk] = pred
    ax.plot(xc[1:], np.abs(truth[1:, k0]), "k-", lw=2, label="真值")
    ax.plot(xc[1:], np.abs(pred2d[1:, k0]), "r--", lw=1.6, label="PINN 反演预测")
    ax.set_xlabel("x (km)"); ax.set_ylabel(f"|ψ| (k={k0})")
    ax.set_title(f"(d) 沿 x 剖面 |ψ|（k={k0}，能量最大行）")
    ax.grid(alpha=0.3); ax.legend(fontsize=9)

    fig.tight_layout()
    out = os.path.join(DOCS, "fig_inversion_gamma.png")
    fig.savefig(out, dpi=140)
    print("saved", out)


if __name__ == "__main__":
    main()