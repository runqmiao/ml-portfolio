#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""17_plot_round4.py — 第四轮：4x2 加密参考解 + warm-start 检验 汇总图。

(a) warm-start：从"监督拟合 FD 解"出发，只用 PDE+BC 训练，relL2 立刻从 0.035 崩到 0.80
(b) 同一次训练的 loss（log10）：起点 3292 → 12
(c) 4x2 加密参考解自身的连续方程残差（按列带，rms）——集中在浅水端（列≥280，占 3.6% 的点）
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


def main():
    fig, ax = plt.subplots(1, 3, figsize=(18, 5))

    # (a)(b) warm-start log
    log = os.path.join(RES, "pinn_damped_S5refx4z2_warm.log")
    its, losses, rls = [], [], []
    for ln in open(log):
        m = re.match(r"\[\s*(\d+)\]\s+loss=([0-9.eE+-]+).*relL2=([0-9.]+)", ln)
        if m:
            its.append(int(m.group(1))); losses.append(float(m.group(2))); rls.append(float(m.group(3)))
    its = np.array(its); losses = np.array(losses); rls = np.array(rls)

    ax[0].plot(its, rls, "-o", color="tab:red")
    ax[0].axhline(0.0337, color="tab:green", ls="--", label="监督拟合初值 (relL2=0.034)")
    ax[0].set_xlabel("Adam 步数")
    ax[0].set_ylabel("relL2 vs 4x2 加密参考解")
    ax[0].set_title("(a) 从 FD 解 warm start，一开 PDE loss 就跑掉")
    ax[0].legend(fontsize=8)
    ax[0].grid(alpha=0.3)

    ax[1].plot(its, np.log10(losses), "-o", color="tab:blue")
    ax[1].set_xlabel("Adam 步数")
    ax[1].set_ylabel("log10(loss)")
    ax[1].set_title("(b) loss：起点 3292（FD 解处）→ 12")
    ax[1].annotate("步0: 3292\n(FD真值处)", xy=(its[0], np.log10(losses[0])),
                   xytext=(its[0] + 500, np.log10(losses[0]) - 0.4), fontsize=8,
                   arrowprops=dict(arrowstyle="->"))
    ax[1].annotate("步500: 31.9", xy=(its[1], np.log10(losses[1])),
                   xytext=(its[1] + 300, np.log10(losses[1]) - 0.5), fontsize=8,
                   arrowprops=dict(arrowstyle="->"))
    ax[1].grid(alpha=0.3)

    bands = ["0-39", "40-79", "80-119", "120-159", "160-199", "200-239", "240-279", "280-319", "320-328"]
    rms = [6.43, 0.27, 0.23, 0.46, 1.13, 2.32, 3.99, 146.02, 859.15]
    ax[2].bar(range(len(bands)), rms, color=["tab:blue"] * 8 + ["tab:red"])
    ax[2].set_xticks(range(len(bands)))
    ax[2].set_xticklabels(bands, rotation=45, fontsize=8)
    ax[2].set_ylabel("连续方程残差 rms")
    ax[2].set_title("(c) 4x2 加密解自身残差：99.6% 的平方质量在列≥280")
    for i in [7, 8]:
        ax[2].text(i, rms[i], f"{rms[i]:.0f}", ha="center", va="bottom", fontsize=8)
    ax[2].grid(alpha=0.3, axis="y")

    fig.tight_layout()
    out = os.path.join(DOC, "fig_damped_round4.png")
    fig.savefig(out, dpi=130)
    print("saved", out)


if __name__ == "__main__":
    main()