#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""44_plot_inversion_round13.py — 第 13 轮反演：γ 收敛加速（牛顿步）+ 4 层 γ(z) 反演 → docs/fig_inversion_round13.png

(a) 标量 γ：GD（12000 步）vs 牛顿步（3000 步），γ0=0.7 / 1.3
(b) 标量 γ：relL2 对真值场
(c) 4 层 γ(z)（节点 k=0/20/50/100）：非均匀真值 [1.5,1,0.7,0.7] 从均匀初值 1 的反演结果
(d) 两条 4 层反演的 relL2 轨迹（平真值 run 的终值写在标注里）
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


def main():
    zg07 = np.load(os.path.join(RES, "inv_g07_s12000.npz"))
    zg13 = np.load(os.path.join(RES, "inv_g13_s12000.npz"))
    n07 = np.load(os.path.join(RES, "inv_g07_s3000_newton.npz"))
    n13 = np.load(os.path.join(RES, "inv_g13_s3000_newton.npz"))
    pflat = np.load(os.path.join(RES, "invprof4b_s4000.npz"))
    pshape = np.load(os.path.join(RES, "invprof4shape_s4000.npz"))
    d = np.load(os.path.join(RES, "fd_damped_S5_e10.npz"))
    zc = d["zc"] / 1000.0

    fig, axs = plt.subplots(2, 2, figsize=(13, 10))

    # (a) scalar gamma trajectories
    ax = axs[0, 0]
    ax.plot(zg07["hist"][:, 0], zg07["hist"][:, 1], color="#1f77b4", lw=1.5, ls="--",
            label=f"GD γ0=0.7 → {float(zg07['gamma_final']):.4f} (12000 步)")
    ax.plot(zg13["hist"][:, 0], zg13["hist"][:, 1], color="#d62728", lw=1.5, ls="--",
            label=f"GD γ0=1.3 → {float(zg13['gamma_final']):.4f} (12000 步)")
    ax.plot(n07["hist"][:, 0], n07["hist"][:, 1], color="#1f77b4", lw=2.2,
            label=f"牛顿 γ0=0.7 → {float(n07['gamma_final']):.4f} (3000 步)")
    ax.plot(n13["hist"][:, 0], n13["hist"][:, 1], color="#d62728", lw=2.2,
            label=f"牛顿 γ0=1.3 → {float(n13['gamma_final']):.4f} (3000 步)")
    ax.axhline(1.0, color="k", ls=":", lw=1)
    ax.set_xlabel("step"); ax.set_ylabel("γ")
    ax.set_title("(a) 标量 γ：中心差分 GD vs 抛物线牛顿步")
    ax.grid(alpha=0.3); ax.legend(fontsize=8)

    # (b) scalar relL2
    ax = axs[0, 1]
    ax.plot(zg07["hist"][:, 0], zg07["hist"][:, 4], color="#1f77b4", lw=1.5, ls="--", label="GD γ0=0.7")
    ax.plot(zg13["hist"][:, 0], zg13["hist"][:, 4], color="#d62728", lw=1.5, ls="--", label="GD γ0=1.3")
    ax.plot(n07["hist"][:, 0], n07["hist"][:, 4], color="#1f77b4", lw=2.2, label="牛顿 γ0=0.7")
    ax.plot(n13["hist"][:, 0], n13["hist"][:, 4], color="#d62728", lw=2.2, label="牛顿 γ0=1.3")
    ax.set_xlabel("step"); ax.set_ylabel("relL2（对真值场）")
    ax.set_title("(b) 场误差：牛顿 3000 步 vs GD 12000 步")
    ax.grid(alpha=0.3); ax.legend(fontsize=9)

    # (c) layered gamma(z) shape recovery
    ax = axs[1, 0]
    kk = np.arange(200)
    knots = pshape["knots"]
    gtrue = np.interp(kk, knots, np.array([1.5, 1.0, 0.7, 0.7]))
    ginit = np.interp(kk, knots, pshape["g_init"])
    gfin = pshape["gvec_final"]
    ax.plot(-zc, gtrue, "k-", lw=2.2, label="真值 γ(z)=[1.5, 1.0, 0.7, 0.7]")
    ax.plot(-zc, ginit, color="0.55", ls="--", lw=1.4, label="初值 γ(z)=1（均匀）")
    ax.plot(-zc, gfin, color="#d62728", lw=2.0, label="反演终值 " + str(np.round(pshape["g_final"], 3)))
    ax.plot(-zc[knots], pshape["g_final"], "o", color="#d62728", ms=5)
    ax.set_xlabel("深度 (km)"); ax.set_ylabel("γ")
    ax.set_title("(c) 4 层 γ(z) 反演（节点 k=0/20/50/100，4000 步）")
    ax.set_xlim(0, 2.4); ax.grid(alpha=0.3); ax.legend(fontsize=8, loc="upper right")

    # (d) relL2 histories of profile runs
    ax = axs[1, 1]
    h = pshape["hist"]; ax.plot(h[:, 0], h[:, -1], color="#d62728", lw=2.0,
                                label="非均匀真值：初值 1 → " + str(np.round(pshape["g_final"], 3)))
    h = pflat["hist"]; ax.plot(h[:, 0], h[:, -1], color="#1f77b4", lw=2.0,
                               label="平真值 γ=1：初值 [0.65,0.75,1.25,1.35] → " + str(np.round(pflat["g_final"], 3)))
    ax.set_xlabel("step"); ax.set_ylabel("relL2（对各自真值场）")
    ax.set_title("(d) 4 层 γ(z) 反演：场误差轨迹（最终 0.0209 / 0.0215）")
    ax.grid(alpha=0.3); ax.legend(fontsize=8)

    fig.tight_layout()
    out = os.path.join(DOCS, "fig_inversion_round13.png")
    fig.savefig(out, dpi=140)
    print("saved", out)


if __name__ == "__main__":
    main()