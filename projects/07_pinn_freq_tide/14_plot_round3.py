#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""14_plot_round3.py — 第三轮（S5 阻尼 PINN）汇总图。

(a) relL2 曲线：normbc / da564 / wb1000 / ft / bc1disc
(b) 逐列 相位相关 & 幅值比（da64_wd10）
(c) FD 真值自身的连续方程残差（逐列 rms，4 阶差分估计） vs PINN 的 pde 损失
(d) X=1 辐射 BC 一致性：FD 真值 vs PINN（|R| rms / |i c psi| rms）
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
DOC = os.path.join(HERE, "docs")


def read_log(tag):
    path = os.path.join(RES, tag + ".log")
    its, rls = [], []
    for ln in open(path):
        m = re.match(r"\[\s*(\d+)\].*relL2=([0-9.]+)", ln)
        if m:
            its.append(int(m.group(1)))
            rls.append(float(m.group(2)))
    return np.array(its), np.array(rls)


def main():
    runs = [
        ("pinn_damped_S5_e10_da64_wd10", "da64 wd=10 (0.570)", "tab:brown"),
        ("pinn_damped_S5_e10_normbc", "归一化辐射BC (0.843)", "tab:blue"),
        ("pinn_damped_S5_e10_da564_wd10", "564 点监督 (0.547)", "tab:green"),
        ("pinn_damped_S5_e10_da64_wd10_wb1000", "wb=1000 (0.674)", "tab:red"),
        ("pinn_damped_S5_e10_da64_wd10_bc1disc", "离散辐射BC (0.xxx)", "tab:purple"),
    ]
    fig, ax = plt.subplots(2, 2, figsize=(15, 10))

    # (a)
    for tag, lab, col in runs:
        p = os.path.join(RES, tag + ".log")
        if not os.path.exists(p):
            continue
        it, rl = read_log(tag)
        lab2 = lab.replace("0.xxx", f"{rl[-1]:.3f}")
        ax[0, 0].plot(it, rl, "-o", ms=3, color=col, label=lab2)
    ax[0, 0].set_xlabel("Adam 步数")
    ax[0, 0].set_ylabel("relL2 vs FD 参考解")
    ax[0, 0].set_title("(a) 第三轮：各方案 relL2 曲线")
    ax[0, 0].legend(fontsize=8)
    ax[0, 0].grid(alpha=0.3)

    # (b) 逐列相位相关和幅值比
    d = np.load(os.path.join(RES, "fd_damped_S5_e10.npz"))
    psi, wet = d["psi"], d["wet"]
    p = np.load(os.path.join(RES, "pinn_damped_S5_e10_da64_wd10.npz"))
    pr = np.zeros_like(psi)
    pr[p["ii"], p["kk"]] = p["pred"]
    cols = np.arange(1, 83)
    corr, ratio, ph = [], [], []
    for c in cols:
        m = wet[c]
        t, q = psi[c, m], pr[c, m]
        nt, nq = np.linalg.norm(t), np.linalg.norm(q)
        corr.append(abs(np.vdot(t, q)) / (nt * nq + 1e-30))
        ratio.append(nq / (nt + 1e-30))
        ph.append(np.degrees(np.angle(np.vdot(t, q))))
    ax[0, 1].plot(cols, corr, "-", color="tab:blue", label="相位相关 |<t,p>|/|t||p|")
    ax[0, 1].plot(cols, ratio, "-", color="tab:orange", label="幅值比 |p|/|t|")
    ax[0, 1].axhline(1.0, color="gray", ls=":", lw=1)
    ax[0, 1].set_xlabel("x 网格列")
    ax[0, 1].set_ylabel("0-1 / 比值")
    ax[0, 1].set_title("(b) da64_wd10 逐列：相位对、幅值只有 0.3-0.5")
    ax[0, 1].legend(fontsize=8)
    ax[0, 1].grid(alpha=0.3)

    # (c) FD 真值自身的连续残差（逐列）
    xc, zc, H, n2, om, eps = d["xc"], d["zc"], d["H"], d["n2"], float(d["om"]), float(d["eps"])
    kbot = d["kbot"]
    omt = om * (1 + 1j * eps)
    Hmax, L = H.max(), xc[-1] - xc[0]
    NX, NZ = psi.shape
    dx = 1.0 / (NX - 1)
    dZ = abs(zc[0] - zc[1]) / Hmax
    coef = (1 - n2 / omt ** 2) * (Hmax / L) ** 2
    res = np.full((NX, NZ), np.nan + 0j)
    for k in range(NZ):
        for i in range(2, NX - 2):
            if wet[i - 2:i + 3, k].all():
                uxx = (-psi[i - 2, k] + 16 * psi[i - 1, k] - 30 * psi[i, k]
                       + 16 * psi[i + 1, k] - psi[i + 2, k]) / (12 * dx ** 2)
                res[i, k] = coef[k] * uxx
    for i in range(NX):
        for k in range(2, kbot[i] - 2):
            uzz = (-psi[i, k - 2] + 16 * psi[i, k - 1] - 30 * psi[i, k]
                   + 16 * psi[i, k + 1] - psi[i, k + 2]) / (12 * dZ ** 2)
            res[i, k] = uzz if np.isnan(res[i, k].real) else res[i, k] + uzz
    col_rms = []
    for c in range(NX):
        mm = ~np.isnan(res[c].real)
        col_rms.append(np.sqrt(np.mean(np.abs(res[c, mm]) ** 2)) if mm.sum() else np.nan)
    ax[1, 0].plot(np.arange(NX), col_rms, "-o", ms=2.5, color="tab:red",
                  label="FD 真值的连续方程残差 rms")
    ax[1, 0].axhline(np.sqrt(5.0), color="tab:blue", ls="--",
                     label="PINN 的 pde loss 开方（rms≈2.2）")
    ax[1, 0].set_xlabel("x 网格列")
    ax[1, 0].set_ylabel("|残差| rms")
    ax[1, 0].set_title("(c) FD 真值自己在浅水段不满足连续方程（列≥70 爆掉）")
    ax[1, 0].legend(fontsize=8)
    ax[1, 0].grid(alpha=0.3)

    # (d) 用 PINN 的 loss 给 FD 真值打分
    x = np.arange(2); w = 0.36
    vals_fd = [1721.0, 6707.0]
    vals_p = [3.45, 0.016]
    ax[1, 1].bar(x - w / 2, vals_fd, w, color="tab:red", label="FD 真值")
    ax[1, 1].bar(x + w / 2, vals_p, w, color="tab:blue", label="PINN (da64)")
    for i in range(2):
        ax[1, 1].text(x[i] - w / 2, vals_fd[i], f"{vals_fd[i]:.0f}", ha="center", va="bottom")
        ax[1, 1].text(x[i] + w / 2, vals_p[i], f"{vals_p[i]:.1f}", ha="center", va="bottom")
    ax[1, 1].set_xticks(x); ax[1, 1].set_xticklabels(["pde loss", "wb·l1（辐射 BC）"])
    ax[1, 1].set_title("(d) 用 PINN 的 loss 给 FD 真值打分：≈8400 vs 3.5")
    ax[1, 1].legend(fontsize=8)
    ax[1, 1].grid(alpha=0.3, axis="y")

    fig.tight_layout()
    out = os.path.join(DOC, "fig_damped_round3.png")
    fig.savefig(out, dpi=130)
    print("saved", out)


if __name__ == "__main__":
    main()