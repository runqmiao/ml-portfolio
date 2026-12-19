#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""54_plot_round18.py — 第 18 轮：地形形状（ky=2）跨地形泛化 + 多地形混合训练 → docs/fig_round18_generalization.png

数据：
  fd3d_S5_e10_ny8_a15_ym2.npz（32_fd_3d --ymode 2 生成）
  eval3d_a15s3000_on_ym2 / eval3d_a15s12000_on_ym2 / eval3d_ym2s3000_on_a15
  pinn3d_ilu5e4_ny8_ym2_s3000（域内）、pinn3d_ft_a15to_ym2_s1500（微调）
  pinn3d_mix_a05a30_s3000*（混合：sum/alt 各 lr）、pinn3d_mixft_a15init_a05a30_s1500（热启动混合）
  pinn3d_seq_a15_a05_a30_s1500 + eval3d_seq_a05a30_on_{a05,a15}
2×2:
(a) ky=2 形状迁移柱：2D铺y / 零样本 / 域内 / 微调，含 a15 反向列
(b) 地形扰动 (H3−H)/H 沿 y 的形状：ky=1 vs ky=2
(c) {a05,a30} 混合训练轨迹（sum/alt、不同 lr、热启动），含单地形参考与 δ/2 折中下界
(d) 一个网络能否装两个地形：顺序微调后遗忘 vs 混合微调 vs 单地形域内
"""
import os
import re
import glob

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm

_ttf = os.path.join(os.path.dirname(matplotlib.__file__), "mpl-data", "fonts", "ttf")
for _f in glob.glob(os.path.join(_ttf, "*.ttf")):
    fm.fontManager.addfont(_f)

plt.rcParams["font.sans-serif"] = ["Arial Unicode MS", "Hiragino Sans GB", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
DOCS = os.path.join(HERE, "docs")


def parse_mixed_log(name):
    """混合日志行: [  500] relL2: [a b] mean=0.xxxx L: [...] 42s"""
    xs, ys = [], []
    with open(os.path.join(RES, name + ".log")) as f:
        for ln in f:
            m = re.match(r"^\[\s*(\d+)\]\s+relL2: \[.*?\]\s+mean=([\d.]+)", ln)
            if m:
                xs.append(int(m.group(1))); ys.append(float(m.group(2)))
    return np.array(xs), np.array(ys)


def parse_33_log(name):
    xs, ys = [], []
    with open(os.path.join(RES, name + ".log")) as f:
        for ln in f:
            m = re.match(r"^\[\s*(\d+)\]\s+L=([\d.eE+-]+)\s+relL2=([\d.]+)", ln)
            if m:
                xs.append(int(m.group(1))); ys.append(float(m.group(3)))
    return np.array(xs), np.array(ys)


def main():
    # ---------- 数值 ----------
    z_ym2_s3 = np.load(os.path.join(RES, "eval3d_a15s3000_on_ym2.npz"))
    z_ym2_s12 = np.load(os.path.join(RES, "eval3d_a15s12000_on_ym2.npz"))
    z_ym2_rev = np.load(os.path.join(RES, "eval3d_ym2s3000_on_a15.npz"))
    ym2_in = np.load(os.path.join(RES, "pinn3d_ilu5e4_ny8_ym2_s3000.npz"))
    ft_ym2 = np.load(os.path.join(RES, "pinn3d_ft_a15to_ym2_s1500.npz"))
    seq_on_a05 = np.load(os.path.join(RES, "eval3d_seq_a05a30_on_a05.npz"))
    seq_on_a15 = np.load(os.path.join(RES, "eval3d_seq_a05a30_on_a15.npz"))
    seq_a30 = float(np.load(os.path.join(RES, "pinn3d_seq_a15_a05_a30_s1500.npz"))["rel"])
    mixft = np.load(os.path.join(RES, "pinn3d_mixft_a15init_a05a30_s1500.npz"))
    mixft_on_a15 = np.load(os.path.join(RES, "eval3d_mixft_on_a15.npz"))

    base_ym2, base_a15 = 0.1019, 0.0934
    in_a05, in_a15, in_a30 = 0.0319, 0.0408, 0.0474

    print("ym2 zero-shot s3000", float(z_ym2_s3["rel"]), "s12000", float(z_ym2_s12["rel"]))
    print("ym2 reverse on a15", float(z_ym2_rev["rel"]))
    print("ym2 in-domain", float(ym2_in["rel"]), "ft", float(ft_ym2["rel"]))
    print("seq: a30", seq_a30, "a05", float(seq_on_a05["rel"]), "a15", float(seq_on_a15["rel"]))
    print("mixft: rels", mixft["rels"], "on a15", float(mixft_on_a15["rel"]))

    fig, axs = plt.subplots(2, 2, figsize=(15.5, 11), gridspec_kw=dict(hspace=0.34, wspace=0.24))

    # ---------- (a) ky=2 柱 ----------
    ax = axs[0, 0]
    labels = ["2D 铺 y\n基线", "a15 零样本\ns3000", "a15 零样本\ns12000", "ym2 域内\n3000 步",
              "a15→ym2\n微调 1500", "2D 铺 y\n基线", "ym2 模型\n零样本", "a15 域内\n3000 步"]
    vals = [base_ym2, float(z_ym2_s3["rel"]), float(z_ym2_s12["rel"]), float(ym2_in["rel"]),
            float(ft_ym2["rel"]), base_a15, float(z_ym2_rev["rel"]), in_a15]
    cols = ["0.62", "#1f77b4", "#17becf", "#2ca02c", "#ff7f0e", "0.62", "#1f77b4", "#2ca02c"]
    xs = np.array([0, 1, 2, 3, 4, 6, 7, 8])
    ax.bar(xs, vals, width=0.72, color=cols)
    for x, v in zip(xs, vals):
        ax.text(x, v + 0.004, f"{v:.3f}", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(xs); ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylim(0, 0.175)
    ax.axvline(5.0, color="0.75", lw=1, ls=":")
    ax.text(2.0, 0.163, "测试：ky=2 地形（amp=0.15，沿 y 波数翻倍）", ha="center", fontsize=9.5)
    ax.text(7.0, 0.163, "反向：测试 a15 (ky=1)", ha="center", fontsize=9.5)
    ax.set_ylabel("relL2")
    ax.set_title("(a) 地形形状变化（ky=1→2）的零样本迁移与微调\n单地形域内参照 a15=0.041；两个方向的零样本都失败，微调 1500 步可恢复")

    # ---------- (b) 地形扰动形状 ----------
    d1 = np.load(os.path.join(RES, "fd3d_S5_e10_ny8_a15.npz"))
    d2 = np.load(os.path.join(RES, "fd3d_S5_e10_ny8_a15_ym2.npz"))
    axb = axs[0, 1]

    def dist_pct(d):
        H3 = d["H3"]; H = H3.mean(axis=1, keepdims=True)  # 近似 H(x)：用 amp 扰动关于 y 的均值≈H（cos 均值为 0）
        return (H3 / H - 1.0) * 100.0

    P1, P2 = dist_pct(d1), dist_pct(d2)
    x0, x1 = float(d1["xc"][0]), float(d1["xc"][-1])
    vmax = max(np.abs(P1).max(), np.abs(P2).max())
    gap = np.full((4, P1.shape[0]), np.nan)
    Q = np.vstack([P1.T, gap, P2.T])          # (8+4+8, NX)
    im = axb.imshow(Q, origin="lower", aspect="auto", cmap="RdBu_r", vmin=-vmax, vmax=vmax,
                    extent=[x0 / 1000, x1 / 1000, 0, Q.shape[0]])
    axb.set_yticks([4, 8 + 4 + 4]); axb.set_yticklabels(["ky=1\n(a15)", "ky=2\n(ym2)"], fontsize=9)
    axb.set_xlabel("x [km]（S5 断面，ny=8，amp=0.15）", fontsize=9)
    axb.set_title("(b) 地形相对起伏 (H3−H(x))/H(x) [%]\n上：ky=1（a15）；下：ky=2（ym2，沿 y 波数翻倍）", fontsize=10.5)
    cb = fig.colorbar(im, ax=axb, pad=0.02, fraction=0.035)
    cb.set_label("%", fontsize=8)

    # ---------- (c) 混合训练轨迹 ----------
    ax = axs[1, 0]
    xr, yr = parse_33_log("pinn3d_ilu5e4_ny8_s3000")
    ax.plot(xr, yr, color="0.45", lw=1.8, label="单地形 a15 参考 (33, 3000 步)")
    # sum lr 1e-3：日志文件被同 tag 的 alt 运行覆盖，数值取自运行时的 stdout 记录
    ax.plot([0, 500, 1000, 1500, 2000, 2500, 2999], [0.9834, 0.2355, 83.62, 228.6, 285.7, 303.0, 305.3],
            "-o", ms=4, color="#d62728", label="sum, lr=1e-3")
    xa, ya = parse_mixed_log("pinn3d_mix_a05a30_s3000")
    ax.plot(xa, ya, "-o", ms=4, color="#9467bd", label="alt, lr=1e-3")
    x5, y5 = parse_mixed_log("pinn3d_mix_a05a30_s3000_lr5e4")
    ax.plot(x5, y5, "-s", ms=4, color="#ff7f0e", label="alt, lr=5e-4")
    x2, y2 = parse_mixed_log("pinn3d_mix_a05a30_sum_lr2e4_s3000")
    ax.plot(x2, y2, "-^", ms=5, color="#8c564b", label="sum, lr=2e-4（1000 步停）")
    xf, yf = parse_mixed_log("pinn3d_mixft_a15init_a05a30_s1500")
    ax.plot(xf, yf, "-d", ms=4, color="#2ca02c", label="热启动 a15 模型, alt lr=2e-4 (1500 步)")
    ax.axhline(0.108, color="k", ls="--", lw=1.2, label="折中下界 δ/2≈0.108（δ=||ψa05−ψa30||/||ψ||=0.215）")
    ax.set_yscale("log"); ax.set_ylim(0.025, 3e4)
    ax.set_xlabel("step"); ax.set_ylabel("relL2（两任务均值，log）")
    ax.set_title("(c) {a05,a30} 混合训练轨迹：从头训均发散，热启动后停在 0.146\n（初始梯度余弦 0.53 不冲突；失败发生在约 1000 步后的优化阶段）", fontsize=10.5)
    ax.legend(fontsize=7.2, loc="upper left", ncol=2, framealpha=0.92)
    ax.grid(alpha=0.25, which="both")

    # ---------- (d) 一个网络装两个地形 ----------
    ax = axs[1, 1]
    terrains = ["a05", "a15", "a30"]
    in_dom = [in_a05, in_a15, in_a30]
    seq = [float(seq_on_a05["rel"]), float(seq_on_a15["rel"]), seq_a30]
    mix_ft = [float(mixft["rels"][0]), float(mixft_on_a15["rel"]), float(mixft["rels"][1])]
    w = 0.26
    xs = np.arange(3)
    b1 = ax.bar(xs - w, in_dom, w, color="#2ca02c", label="单地形域内 3000 步（参照）")
    b2 = ax.bar(xs, mix_ft, w, color="#2ca02c", alpha=0.45, hatch="//",
                label="a15 模型→{a05,a30} 混合微调 1500 步")
    b3 = ax.bar(xs + w, seq, w, color="#d62728", alpha=0.8, label="a15→a05→a30 顺序微调 1500 步")
    for bars in (b1, b2, b3):
        for r in bars:
            ax.text(r.get_x() + r.get_width() / 2, r.get_height() + 0.004, f"{r.get_height():.3f}",
                    ha="center", va="bottom", fontsize=8)
    ax.set_xticks(xs); ax.set_xticklabels(["测试 a05", "测试 a15", "测试 a30"])
    ax.set_ylabel("relL2"); ax.set_ylim(0, 0.27)
    ax.legend(fontsize=8, loc="upper left")
    ax.set_title("(d) 一个网络装不下两个地形：顺序微调后 a05/a15 回退到 0.23/0.18\n混合微调停在 0.08~0.21 的折中状态（折中下界 δ/2≈0.108）", fontsize=10.5)

    fig.suptitle("第 18 轮：3D PINN 地形形状（ky=2）泛化 + 多地形混合训练", fontsize=13.5, y=0.995)
    outp = os.path.join(DOCS, "fig_round18_generalization.png")
    fig.savefig(outp, dpi=150, bbox_inches="tight")
    print("saved", outp)


if __name__ == "__main__":
    main()