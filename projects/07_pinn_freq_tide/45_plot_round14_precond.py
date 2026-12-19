#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""45_plot_round14_precond.py — 第 14 轮 3D 预条件汇总 → docs/fig_round14_precond.png

2×3:
(a) 各预条件对随机复向量的收缩因子 q = ‖M⁻¹Ax − x‖ / ‖x‖（对数轴）
(b) 3D PINN relL2 vs step（3000 步，三种 ILU：基线 COLAMD 1e-3 / (k,i,j) NATURAL 1e-3 fill150 / COLAMD 5e-4）
(c) q 与 3000 步终场 relL2 的关系：q 最小的 kij 反而最差（"q 小 ≠ 收敛好"）
(d) 代价—精度：每 1000 步耗时 vs 3000 步 relL2，标注因子 nnz
(e) |ψ_pred − ψ_true| 沿 y 平均的 x–z 误差图：基线 COLAMD 1e-3 ILU 3000 步
(f) 同上：COLAMD drop 5e-4 fill50 ILU 3000 步
"""
import os
import re

import glob

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.colors import LogNorm

# matplotlib 自带字体（DejaVu / cm*）不在本机 fontlist 缓存里：对数轴刻度用 mathtext 需要它们，手动注册
_ttf = os.path.join(os.path.dirname(matplotlib.__file__), "mpl-data", "fonts", "ttf")
for _f in glob.glob(os.path.join(_ttf, "*.ttf")):
    try:
        fm.fontManager.addfont(_f)
    except Exception:
        pass

plt.rcParams["font.sans-serif"] = ["Arial Unicode MS", "Hiragino Sans GB", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
DOCS = os.path.join(HERE, "docs")

LINE = re.compile(r"^\[\s*(\d+)\]\s+L=([\d.eE+-]+)\s+relL2=([\d.]+)")


def read_log(name):
    it, L, rel = [], [], []
    with open(os.path.join(RES, name)) as fh:
        for ln in fh:
            m = LINE.match(ln)
            if m:
                it.append(int(m.group(1))); L.append(float(m.group(2))); rel.append(float(m.group(3)))
    return np.array(it), np.array(L), np.array(rel)


def load_pred(fn):
    z = np.load(os.path.join(RES, fn))
    p = np.zeros((83, 200, 8), dtype=np.complex128)
    ids = z["ids"]
    p[ids[:, 0], ids[:, 1], ids[:, 2]] = z["pred"].astype(np.complex128)
    return p, float(z["rel"])


def main():
    d3 = np.load(os.path.join(RES, "fd3d_S5_e10_ny8_a15.npz"))
    psi = d3["psi"]; kbot3 = d3["kbot3"]; xc = d3["xc"]; zc = d3["zc"]; ny = int(d3["ny"])
    NX, NZ = psi.shape[0], psi.shape[1]
    m3 = np.zeros((NX, NZ, ny), dtype=bool)
    for i in range(1, NX):
        for j in range(ny):
            m3[i, :kbot3[i, j] + 1, j] = True
    cnt = m3.sum(axis=2)

    it_b, L_b, r_b = read_log("pinn3d_ilu_ny8_s3000.log")
    it_k, L_k, r_k = read_log("pinn3d_ilukij_ny8_s3000.log")
    it_5, L_5, r_5 = read_log("pinn3d_ilu5e4_ny8_s3000.log")
    it_e, L_e, r_e = read_log("pinn3d_exact_ny8_s4000.log")
    it_12, L_12, r_12 = read_log("pinn3d_ilu_ny8_s12000.log")

    fig = plt.figure(figsize=(19, 11))
    gs = fig.add_gridspec(2, 3, hspace=0.28, wspace=0.26)

    # (a) q bars
    ax = fig.add_subplot(gs[0, 0])
    bars = [
        ("COLAMD drop5e-4 fill50", 0.0860, "#2ca02c"),
        ("(k,i,j) NATURAL drop1e-3 fill150", 0.0661, "#9467bd"),
        ("COLAMD drop1e-3 fill50（基线）", 0.130, "#1f77b4"),
        ("(k,i,j) NATURAL drop1e-3 fill50", 0.1005, "#9467bd"),
        ("block-Jacobi（按 j 分块 2D ILU）", 0.514, "#ff7f0e"),
        ("z-line（三对角列精确解）", 0.589, "#ff7f0e"),
        ("union-mask y-Fourier（8 个 2D splu）", 7.35, "#ff7f0e"),
    ]
    names = [b[0] for b in bars][::-1]; vals = [b[1] for b in bars][::-1]; cols = [b[2] for b in bars][::-1]
    ypos = np.arange(len(names))
    ax.barh(ypos, vals, color=cols, alpha=0.9)
    ax.set_xscale("log")
    ax.set_yticks(ypos); ax.set_yticklabels(names, fontsize=8)
    for y, v in zip(ypos, vals):
        ax.text(v * 1.15, y, f"{v:.3g}", va="center", fontsize=8)
    ax.set_xlim(0.03, 60)
    ax.axvline(1.0, color="k", ls=":", lw=1)
    ax.text(1.1, 6.3, "q=1（无收缩）", fontsize=7.5)
    ax.set_xlabel("q = ‖M⁻¹Ax − x‖ / ‖x‖（随机复向量）")
    ax.set_title("(a) 3D 预条件收缩因子（NY=8, n=88676）\nblock Gauss–Seidel 发散（q=63.8 →）；exact splu: q=0（未画）", fontsize=10)
    ax.grid(alpha=0.3, axis="x")

    # (b) relL2 curves
    ax = fig.add_subplot(gs[0, 1])
    ax.plot(it_b, r_b, color="#1f77b4", lw=1.8, label=f"基线 COLAMD 1e-3（3000 步 → {r_b[-1]:.4f}）")
    ax.plot(it_k, r_k, color="#9467bd", lw=1.8, label=f"(k,i,j) NATURAL 1e-3 fill150（→ {r_k[-1]:.4f}）")
    ax.plot(it_5, r_5, color="#2ca02c", lw=2.2, label=f"COLAMD 5e-4 fill50（→ {r_5[-1]:.4f}）")
    ax.axhline(r_12[-1], color="#1f77b4", ls=":", lw=1.2, label=f"参考：基线 ILU 12000 步 {r_12[-1]:.4f}")
    ax.axhline(r_e[-1], color="#d62728", ls=":", lw=1.2, label=f"参考：exact splu 4000 步 {r_e[-1]:.4f}")
    ax.set_xlim(0, 4700)
    ax.set_xlabel("step"); ax.set_ylabel("relL2（对 3D FD 解）")
    ax.set_title("(b) 3D PINN relL2：换预条件的差别")
    ax.grid(alpha=0.3); ax.legend(fontsize=7.5, loc="center right")

    # (c) q vs relL2
    ax = fig.add_subplot(gs[0, 2])
    pts = [
        ("exact splu", 0.0, r_e[np.searchsorted(it_e, 3000)], "#d62728"),
        ("COLAMD 5e-4", 0.0860, r_5[-1], "#2ca02c"),
        ("COLAMD 1e-3\n（基线）", 0.130, r_b[-1], "#1f77b4"),
        ("(k,i,j) NATURAL\nfill150", 0.0661, r_k[-1], "#9467bd"),
    ]
    offs = {"exact splu": (8, 6), "COLAMD 5e-4": (8, 4), "COLAMD 1e-3\n（基线）": (9, 8),
            "(k,i,j) NATURAL\nfill150": (-10, 4)}
    has = {"(k,i,j) NATURAL\nfill150": "right"}
    for nm, q, y, c in pts:
        xq = max(q, 0.015)
        ax.scatter(xq, y, s=90, color=c, zorder=5)
        ax.annotate(nm + ("" if q > 0 else "\n（q=0，点画在 0.015 处）"),
                    (xq, y), textcoords="offset points", xytext=offs[nm], fontsize=8,
                    ha=has.get(nm, "left"))
    ax.set_xscale("log")
    ax.set_xlim(0.012, 0.5)
    ax.set_ylim(-0.02, 0.72)
    ax.set_xlabel("q（对数）"); ax.set_ylabel("3000 步 relL2")
    ax.set_title("(c) q 最小 ≠ 场误差最小：kij 反例")
    ax.grid(alpha=0.3)

    # (d) cost vs accuracy
    ax = fig.add_subplot(gs[1, 0])
    # 每 1000 步耗时：从各日志 1000 步时间戳取
    def t1000(name):
        with open(os.path.join(RES, name)) as fh:
            for ln in fh:
                m = re.match(r"^\[\s*1000\]\s+.*\s(\d+)s", ln)
                if m:
                    return float(m.group(1))
    cost = [
        ("exact splu", t1000("pinn3d_exact_ny8_s4000.log"), r_e[np.searchsorted(it_e, 3000)], "65.8M", "#d62728"),
        ("COLAMD 5e-4", t1000("pinn3d_ilu5e4_ny8_s3000.log"), r_5[-1], "21.8M", "#2ca02c"),
        ("COLAMD 1e-3（基线）", t1000("pinn3d_ilu_ny8_s3000.log"), r_b[-1], "18.5M", "#1f77b4"),
        ("(k,i,j) NATURAL", t1000("pinn3d_ilukij_ny8_s3000.log"), r_k[-1], "12.2M", "#9467bd"),
    ]
    offs = {"exact splu": (8, 6), "COLAMD 5e-4": (10, -14), "COLAMD 1e-3（基线）": (10, 14),
            "(k,i,j) NATURAL": (8, 4)}
    for nm, t, y, nnz, c in cost:
        ax.scatter(t, y, s=90, color=c, zorder=5)
        ax.annotate(f"{nm}\nnnz={nnz}", (t, y), textcoords="offset points", xytext=offs[nm], fontsize=8)
    ax.set_xlabel("每 1000 步耗时（s）"); ax.set_ylabel("3000 步 relL2")
    ax.set_title("(d) 代价 vs 精度（CPU；exact 每步约 2 倍）")
    ax.set_xlim(60, 190); ax.set_ylim(0, 0.68)
    ax.grid(alpha=0.3)

    # (e)(f) error maps
    p_b, _ = load_pred("pinn3d_ilu_fd3d_S5_e10_ny8_a15_masknorm1.npz")
    p_5, _ = load_pred("pinn3d_ilu5e4_ny8_s3000.npz")
    vmax = 0.0
    for p in (p_b, p_5):
        e = np.abs(p - psi)
        em = (e * m3).sum(axis=2) / np.maximum(cnt, 1)
        vmax = max(vmax, em[m3.any(axis=2)].max())
    for k, (p, ttl) in enumerate([(p_b, "(e) |ψ_pred − ψ_true| 沿 y 平均：基线 COLAMD 1e-3 ILU，3000 步（relL2 0.0931）"),
                                   (p_5, "(f) 同上：COLAMD drop 5e-4 fill50 ILU，3000 步（relL2 0.0408）")]):
        ax = fig.add_subplot(gs[1, 1 + k])
        e = np.abs(p - psi)
        em = (e * m3).sum(axis=2) / np.maximum(cnt, 1)
        em = np.where(m3.any(axis=2), em, np.nan)
        pc = ax.pcolormesh(xc / 1000.0, zc / 1000.0, em.T, shading="nearest",
                           cmap="magma_r", norm=LogNorm(vmin=1e-3, vmax=max(vmax, 1e-2)))
        cb = fig.colorbar(pc, ax=ax, pad=0.02)
        cb.set_label("|误差|（y 平均）")
        ax.set_xlabel("x (km)"); ax.set_ylabel("z (km)")
        ax.set_title(ttl, fontsize=10)

    out = os.path.join(DOCS, "fig_round14_precond.png")
    fig.savefig(out, dpi=140, bbox_inches="tight")
    print("saved", out, "vmax", vmax)


if __name__ == "__main__":
    main()