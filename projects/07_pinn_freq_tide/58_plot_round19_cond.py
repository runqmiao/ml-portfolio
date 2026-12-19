#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""58_plot_round19_cond.py — 第 19 轮：地形条件化 3D PINN → docs/fig_round19_cond.png

数据：
  pinn3d_cond_a05a30_s3000*.log（条件 full, alt, 3000）
  pinn3d_cond_a05a30_sum_s3000*.log（条件 full, sum, 3000）
  pinn3d_cond_a05a30_sum_s12000.log（条件 full, sum, 12000，约 4000 步发散）
  pinn3d_cond_a05a30_sum_ft6k_lr2e4.log（从 s3000 续训，lr 2e-4，约 2000 步后发散）
  pinn3d_condamp_a05a30_sum_s3000.log（消融：只给标量 amp，~1500 步发散）
  pinn3d_condlocal_a05a30_sum_s3000.log（消融：只给局部 hh/anom，~1500 步发散）
  pinn3d_cond_a05a15_sum_s3000*.log（训练 a05+a15，留出 a30）
  evalcond_*.npz（57_eval_3d_cond.py 的零样本评估）
  probe_cond_a05a30sum_on_a15.npz（59_cond_feature_probe.py 的推理期特征替换探针）
布局 2 行：上排 (a)(b)(c)，下排 (d) + (e) 跨两列。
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


def parse_log(name):
    xs, ys = [], []
    with open(os.path.join(RES, name + ".log")) as f:
        for ln in f:
            m = re.match(r"^\[\s*(\d+)\]\s+relL2: \[.*?\]\s+mean=([\d.eE+-]+)", ln)
            if m:
                xs.append(int(m.group(1))); ys.append(float(m.group(2)))
    return np.array(xs), np.array(ys)


def last_rel(name):
    xs, ys = parse_log(name)
    return float(ys[-1]) if len(ys) else np.nan


def z(name):
    return float(np.load(os.path.join(RES, name + ".npz"))["rel"])


def main():
    fig = plt.figure(figsize=(22, 11.5))
    gs = fig.add_gridspec(2, 6, hspace=0.36, wspace=1.15,
                          left=0.045, right=0.985, top=0.925, bottom=0.065)
    ax_a = fig.add_subplot(gs[0, 0:2])
    ax_b = fig.add_subplot(gs[0, 2:4])
    ax_c = fig.add_subplot(gs[0, 4:6])
    ax_d = fig.add_subplot(gs[1, 0:2])
    ax_e = fig.add_subplot(gs[1, 2:6])

    # ---------- (a) 训练曲线 ----------
    curves = [
        ("无条件 alt, lr 5e-4（第 18 轮）", "pinn3d_mix_a05a30_s3000_lr5e4", "0.45", "--", None),
        ("条件 full, alt, lr 5e-4", "pinn3d_cond_a05a30_s3000", "#1f77b4", "-", "o"),
        ("条件 full, sum, lr 5e-4", "pinn3d_cond_a05a30_sum_s3000", "#2ca02c", "-", "s"),
        ("条件 full, sum, 12000 步", "pinn3d_cond_a05a30_sum_s12000", "#17becf", "-", "^"),
        ("条件 full, sum, s3000 续训 lr 2e-4", "pinn3d_cond_a05a30_sum_ft6k_lr2e4", "#9467bd", "-", "v"),
        ("消融: 只给 amp, sum", "pinn3d_condamp_a05a30_sum_s3000", "#d62728", "-", "d"),
        ("消融: 只给局部 hh/anom, sum", "pinn3d_condlocal_a05a30_sum_s3000", "#ff7f0e", "-", "P"),
    ]
    ax = ax_a
    for lab, name, col, ls, mk in curves:
        if not os.path.exists(os.path.join(RES, name + ".log")):
            continue
        x, y = parse_log(name)
        if len(x) == 0:
            continue
        ax.plot(x, y, ls=ls, marker=mk, ms=4, color=col, lw=1.7, label=lab)
        print(f"{name}: n={len(x)} last=({x[-1]},{y[-1]:.4f})")
    ax.axhline(0.108, color="k", ls="--", lw=1.2, label="无条件折中下界 δ/2≈0.108")
    ax.axhline(0.0408, color="0.6", ls=":", lw=1.1, label="单地形 a15 域内 0.041（参照）")
    ax.set_yscale("log"); ax.set_ylim(0.025, 3e3); ax.set_xlim(-100, 12500)
    ax.set_xlabel("step"); ax.set_ylabel("relL2（各任务均值，log）")
    ax.set_title("(a) {a05,a30} 联合训练：条件化（full）后可越过 δ/2 下界；\n长训与续训仍会在 ~1e-3 损失处失稳，只给 amp 标量的消融也发散")
    ax.legend(fontsize=7.2, loc="upper left", ncol=2, framealpha=0.92)
    ax.grid(alpha=0.25, which="both")

    # ---------- (b) 零样本柱 ----------
    ax = ax_b
    groups = ["测试 a15\n(amp 内插)", "测试 a30\n(amp 外推)", "测试 ym2\n(未见形状)"]
    b2 = np.load(os.path.join(RES, "base2d_amp_scan.npz"))
    amps_b = b2["amps"]; rel_b = b2["rel"]
    v_base = [float(rel_b[2]), float(rel_b[5]), float(b2["rel_a15_ym2"])]
    v_uncond = [0.0789, 0.1870, 0.1365]
    v_cond = [z("evalcond_a05a30sum_on_a15"), z("evalcond_a05a15sum_on_a30"), z("evalcond_a05a30sum_on_ym2")]
    v_dom = [0.0408, 0.0474, 0.0359]
    xs = np.arange(3); w = 0.2
    b1 = ax.bar(xs - 1.5 * w, v_base, w, color="0.62", label="2D 铺 y 基线")
    b2 = ax.bar(xs - 0.5 * w, v_uncond, w, color="#17becf", label="无条件零样本最优（第 17/18 轮）")
    b3 = ax.bar(xs + 0.5 * w, v_cond, w, color="#2ca02c", label="条件化零样本（sum, s3000）")
    b4 = ax.bar(xs + 1.5 * w, v_dom, w, color="#8c564b", label="单地形域内 3000 步")
    for bars in (b1, b2, b3, b4):
        for r in bars:
            ax.text(r.get_x() + r.get_width() / 2, r.get_height() + 0.004, f"{r.get_height():.3f}",
                    ha="center", va="bottom", fontsize=7.8)
    ax.set_xticks(xs); ax.set_xticklabels(groups)
    ax.set_ylim(0, 0.30); ax.set_ylabel("relL2")
    ax.legend(fontsize=7.8, loc="upper left")
    ax.set_title("(b) 条件化模型的零样本：内插 a15 0.0757（优于 2D 基线 0.0934）\n外推 a30 0.1898 与未见形状 ym2 0.1002 都没收益")

    # ---------- (c) amp 扫描 ----------
    ax = ax_c
    amps = np.array([0.05, 0.10, 0.15, 0.20, 0.25, 0.30])
    m = np.array([
        float(np.load(os.path.join(RES, "pinn3d_cond_a05a30_sum_s3000.npz"))["rels"][0]),
        z("evalcond_a05a30sum_s3_on_a10"),
        z("evalcond_a05a30sum_on_a15"),
        z("evalcond_a05a30sum_s3_on_a20"),
        z("evalcond_a05a30sum_s3_on_a25"),
        float(np.load(os.path.join(RES, "pinn3d_cond_a05a30_sum_s3000.npz"))["rels"][1]),
    ])
    base = np.array(rel_b, dtype=float)
    ax.plot(amps, base, "--", color="0.55", marker="x", ms=6, label="2D 铺 y 基线（不用 3D 信息）")
    ax.plot(amps, m, "-o", color="#2ca02c", lw=2, ms=8, label="条件化 {a05,a30} 模型零样本（s3000）")
    ax.plot(amps[[0, 5]], m[[0, 5]], "o", color="#2ca02c", ms=12, mfc="#2ca02c", label="训练的地形（amp=0.05 / 0.30）")
    ax.plot([0.05, 0.15, 0.30], [0.0319, 0.0408, 0.0474], "D", color="#8c564b", ms=7,
            label="单地形域内 3000 步（a05 / a15 / a30）")
    for x, y in zip(amps, m):
        ax.text(x, y + 0.006, f"{y:.3f}", ha="center", va="bottom", fontsize=8.2)
    ax.set_xlabel("amp（地形扰动幅度）"); ax.set_ylabel("relL2")
    ax.set_ylim(0, 0.27); ax.grid(alpha=0.25)
    ax.legend(fontsize=8, loc="upper left")
    ax.set_title("(c) amp 扫描：条件化模型在未见 amp 上的 relL2 0.066–0.088\n（amp≤0.10 不如 2D 基线，amp≥0.15 优于基线；曲线较平，非 V 形内插）")

    # ---------- (d) 消融/组合柱 ----------
    ax = ax_d
    labels = ["条件 full\nsum s3000\n(a05+a30)\n留出 a15", "条件 full\nalt s3000\n(a05+a30)\n留出 a15",
              "条件 full\nsum s3000\n(a05+a15)\n留出 a30", "消融 amp\nsum s3000", "消融 local\nsum s3000"]
    train_mean = [float(np.load(os.path.join(RES, "pinn3d_cond_a05a30_sum_s3000.npz"))["rel"]),
                  float(np.load(os.path.join(RES, "pinn3d_cond_a05a30_s3000.npz"))["rel"]),
                  float(np.load(os.path.join(RES, "pinn3d_cond_a05a15_sum_s3000.npz"))["rel"]),
                  np.nan, np.nan]
    held = [z("evalcond_a05a30sum_on_a15"), z("evalcond_a05a30sum_on_a15"), z("evalcond_a05a15sum_on_a30"), np.nan, np.nan]
    held[3] = last_rel("pinn3d_condamp_a05a30_sum_s3000")
    held[4] = last_rel("pinn3d_condlocal_a05a30_sum_s3000")
    print("ablation train_mean", train_mean, "held", held)
    xs = np.arange(len(labels)); w = 0.36
    ylim = 0.34
    tr_plot = [min(v, ylim * 0.96) if np.isfinite(v) else 0.0 for v in train_mean]
    hd_plot = [min(v, ylim * 0.96) if np.isfinite(v) else 0.0 for v in held]
    ax.bar(xs - w / 2, tr_plot, w, color="#2ca02c", label="训练地形 relL2 均值")
    ax.bar(xs + w / 2, hd_plot, w, color="#1f77b4", label="留出地形零样本 relL2")
    for i, (a_, b_) in enumerate(zip(train_mean, held)):
        if np.isfinite(a_):
            ax.text(i - w / 2, min(a_, ylim * 0.96) + 0.004, f"{a_:.3f}", ha="center", va="bottom", fontsize=8)
        if np.isfinite(b_):
            tagstr = f"{b_:.2f} 发散" if b_ > ylim else f"{b_:.3f}"
            ax.text(i + w / 2, min(b_, ylim * 0.96) + 0.004, tagstr, ha="center", va="bottom", fontsize=8)
    ax.set_xticks(xs); ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylim(0, ylim); ax.set_ylabel("relL2")
    ax.legend(fontsize=8, loc="upper left")
    ax.set_title("(d) 条件化组合与消融：full 可训（0.073 / 0.054），alt 慢（0.105），\n只给 amp / 只给局部特征都在 ~1500 步发散")

    # ---------- (e) 推理期特征替换探针 ----------
    ax = ax_e
    pn = os.path.join(RES, "probe_cond_a05a30sum_on_a15.npz")
    pr = np.load(pn)
    names = [str(s) for s in pr["names"]]
    vals = [float(v) for v in pr["rel"]]
    pretty = {"orig": "原样（= a15 零样本评测）", "amp->0.05": "amp 通道 → 0.05", "amp->0.175": "amp 通道 → 0.175",
              "amp->0.30": "amp 通道 → 0.30", "no_anom": "去 anom（保留 hh, amp）",
              "flat": "地形压平：hh→H(x)，anom=0",
              "no_cond": "去全部条件（仅 35 维 Fourier）"}
    cols = ["#2ca02c", "#2ca02c", "#2ca02c", "#ff7f0e", "#1f77b4", "#1f77b4", "#d62728"]
    ys = np.arange(len(names))[::-1]
    order = list(range(len(names)))
    for k in order:
        ax.barh(ys[k], vals[k], height=0.62, color=cols[k])
        ax.text(vals[k] + 0.004, ys[k], f"{vals[k]:.4f}", va="center", fontsize=9)
    ax.axvline(float(np.load(os.path.join(RES, "base2d_amp_scan.npz"))["rel"][2]), color="0.45", ls="--", lw=1.2, label="2D 铺 y 基线 0.0934（a15）")
    ax.set_yticks(ys); ax.set_yticklabels([pretty.get(n, n) for n in names], fontsize=9.5)
    ax.set_xlim(0, 0.60); ax.set_xlabel("a15 上的 relL2（网络权重不变，只改输入特征里的条件通道）")
    ax.legend(fontsize=8.5, loc="center right")
    ax.grid(axis="x", alpha=0.25)
    ax.set_title("(e) 推理期特征替换探针（条件 full sum s3000 模型，a15）：改 amp 标量 0.05–0.175 影响小（0.073–0.088），改到 0.30 与局部场冲突 → 0.169；"
                 "\n去 anom → 0.091、压平地形 → 0.086，去掉全部条件特征 → 0.516 → 模型确实依赖 hh/anom 条件特征")
    for k, n in enumerate(names):
        print(f"probe {n}: {vals[k]:.4f}")

    fig.suptitle("第 19 轮：地形条件化 3D PINN（把地形当输入条件）", fontsize=14.5, y=0.985)
    outp = os.path.join(DOCS, "fig_round19_cond.png")
    fig.savefig(outp, dpi=150, bbox_inches="tight")
    print("saved", outp)


if __name__ == "__main__":
    main()