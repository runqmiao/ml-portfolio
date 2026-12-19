#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""51_plot_round17_cross_amp.py — 第 17 轮 3D 跨地形扰动幅度泛化 → docs/fig_round17_cross_amp.png

数据：fd3d_S5_e10_ny8_a{05,15,30}.npz（S5 断面，ny=8，amp=0.05/0.15/0.30）
      pinn3d_ilu5e4_ny8_a{05, ,30}_s3000*.npz（三个域内 3000 步模型，drop 5e-4 fill 50）
      eval3d_a*_on_*.npz（50_eval_3d_cross.py 的零样本评估）
2×2:
(a) 4×3 迁移矩阵（行=训练 amp 的 3000 步模型 + 2D 平移基线，列=测试 amp），黑框=域内
(b) 外推方向柱：2D 平移 / a15 模型 s3000 零样本 / a15 模型 s12000 零样本 / 同 amp 域内 3000 步
(c) 三个 amp 的域内 3000 步训练曲线 + a15 模型零样本水平线
(d) tot / sym / asym 误差分解（a15 零样本 vs 域内，测试 a05 与 a30）
"""
import os
import glob

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib import font_manager as fm

_ttf = os.path.join(os.path.dirname(matplotlib.__file__), "mpl-data", "fonts", "ttf")
for _f in glob.glob(os.path.join(_ttf, "*.ttf")):
    fm.fontManager.addfont(_f)

plt.rcParams["font.sans-serif"] = ["Arial Unicode MS", "Hiragino Sans GB", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
DOCS = os.path.join(HERE, "docs")
AMPS = ["a05", "a15", "a30"]
TAG = {"a05": "a05", "a15": "", "a30": "a30"}   # a15 的 s3000 tag 没带 amp


def stats_pred(pred, ids, dname):
    d = np.load(os.path.join(RES, dname))
    psi = d["psi"].astype(np.complex128); kb = d["kbot3"]; ny = int(d["ny"]); NX, NZ = psi.shape[:2]
    p3 = np.zeros((NX, NZ, ny), np.complex128)
    p3[ids[:, 0], ids[:, 1], ids[:, 2]] = pred.astype(np.complex128)
    m3 = np.zeros((NX, NZ, ny), bool)
    for i in range(1, NX):
        for j in range(ny):
            m3[i, :kb[i, j] + 1, j] = True
    tot = np.linalg.norm((p3 - psi)[m3]) / np.linalg.norm(psi[m3])
    mean_y = psi.mean(axis=2); dev = psi - mean_y[:, :, None]
    ps = p3.mean(axis=2); ms = m3.mean(axis=2) > 0
    sym = np.linalg.norm((ps - mean_y)[ms]) / np.linalg.norm(mean_y[ms])
    pdev = p3 - ps[:, :, None]
    asym = np.linalg.norm((pdev - dev)[m3]) / np.linalg.norm(dev[m3])
    return float(tot), float(sym), float(asym)


def main():
    d = {a: np.load(os.path.join(RES, f"fd3d_S5_e10_ny8_{a}.npz")) for a in AMPS}
    # 2D 平移基线 && y 非对称占比
    psi2 = np.load(os.path.join(RES, "fd_damped_S5_e10.npz"))["psi"]
    base2d, yfrac = {}, {}
    for a in AMPS:
        psi = d[a]["psi"]; kb = d[a]["kbot3"]; ny = int(d[a]["ny"]); NX, NZ = psi.shape[:2]
        m3 = np.zeros((NX, NZ, ny), bool)
        for i in range(1, NX):
            for j in range(ny):
                m3[i, :kb[i, j] + 1, j] = True
        rep = np.broadcast_to(psi2[:, :, None], psi.shape)
        base2d[a] = float(np.linalg.norm((rep - psi)[m3]) / np.linalg.norm(psi[m3]))
        yfrac[a] = float(np.linalg.norm((psi - psi.mean(axis=2, keepdims=True))[m3]) / np.linalg.norm(psi[m3]))

    # 3×3 矩阵：行=训练 amp，列=测试 amp
    M = np.zeros((3, 3)); dec = {}
    for i, tr in enumerate(AMPS):
        for j, te in enumerate(AMPS):
            if tr == te:
                z = np.load(os.path.join(RES, f"pinn3d_ilu5e4_ny8_{TAG[tr] or 'a15'}_s3000.npz".replace("_a15_", "_")))
                M[i, j] = float(z["rel"]); dec[(tr, te)] = stats_pred(z["pred"], z["ids"], f"fd3d_S5_e10_ny8_{te}.npz")
            else:
                z = np.load(os.path.join(RES, f"eval3d_{tr}s3000_on_{te}.npz"))
                M[i, j] = float(z["rel"]); dec[(tr, te)] = (float(z["rel"]), float(z["rel_sym"]), float(z["rel_asym"]))
    # a15 s12000 模型零样本
    z12 = {te: np.load(os.path.join(RES, f"eval3d_a15s12000_on_{te}.npz")) for te in AMPS}
    z12t = {te: float(z12[te]["rel"]) for te in AMPS}

    print("matrix\n", np.round(M, 4))
    print("2D base", {k: round(v, 4) for k, v in base2d.items()}, "yfrac", {k: round(v, 4) for k, v in yfrac.items()})
    print("s12000 zeroshot", {k: round(v, 4) for k, v in z12t.items()})
    for k, v in dec.items():
        print("dec", k, np.round(v, 4))

    fig, axs = plt.subplots(2, 2, figsize=(15.5, 11), gridspec_kw=dict(hspace=0.32, wspace=0.24))

    # (a) 矩阵
    ax = axs[0, 0]
    A = np.vstack([M, [[base2d["a05"], base2d["a15"], base2d["a30"]]]])
    im = ax.imshow(A, cmap="YlOrRd", norm=LogNorm(vmin=0.025, vmax=0.3), aspect="auto")
    for i in range(4):
        for j in range(3):
            ax.text(j, i, f"{A[i, j]:.3f}", ha="center", va="center", fontsize=10,
                    fontweight="bold" if i == j else "normal",
                    color="white" if A[i, j] > 0.16 else "black")
    for i in range(3):
        ax.add_patch(plt.Rectangle((i - 0.5, i - 0.5), 1, 1, fill=False, ec="k", lw=2.2))
    ax.set_xticks(range(3)); ax.set_xticklabels(["测试 a05\n(amp=0.05)", "测试 a15\n(amp=0.15)", "测试 a30\n(amp=0.30)"])
    ax.set_yticks(range(4)); ax.set_yticklabels(["a05 模型\n(3000 步)", "a15 模型\n(3000 步)", "a30 模型\n(3000 步)", "2D 解铺 y\n(无 3D 信息)"])
    ax.set_title("(a) 跨地形扰动幅度迁移矩阵（3000 步模型，relL2）\n黑框=域内；真值 y 非对称占比 0.029 / 0.078 / 0.135")
    fig.colorbar(im, ax=ax, pad=0.02, label="relL2（log 色标）")

    # (b) 外推方向柱
    ax = axs[0, 1]
    xs = np.arange(2); w = 0.18
    ft_a30 = 0.0439   # pinn3d_ft_a15toa30_s1500 终值
    ft_a05 = 0.0272   # pinn3d_ft_a15toa05_s1500 终值
    seen = set()
    for k, te in enumerate(["a05", "a30"]):
        j = 0 if te == "a05" else 2
        entries = [("2D 平移基线", base2d[te], "0.6"),
                   ("a15 模型零样本 (s3000)", M[1, j], "#1f77b4"),
                   ("a15 模型零样本 (s12000)", z12t[te], "#17becf"),
                   ("同 amp 域内 3000 步", M[j, j], "#2ca02c")]
        entries.append((f"a15→{te} 微调 1500 步", ft_a05 if te == "a05" else ft_a30,
                        "#ff7f0e" if te == "a30" else "#9467bd"))
        n = len(entries)
        for i, (lab, v, c) in enumerate(entries):
            ax.bar(xs[k] + (i - (n - 1) / 2) * w, v, w, color=c, label=(lab if lab not in seen else None))
            seen.add(lab)
            ax.text(xs[k] + (i - (n - 1) / 2) * w, v + 0.004, f"{v:.3f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(xs); ax.set_xticklabels(["测试 a05（地形扰动减到 1/3）", "测试 a30（地形扰动翻倍）"])
    ax.set_ylim(0, 0.29); ax.set_ylabel("relL2")
    ax.set_title("(b) 零样本外推远不如域内；微调 1500 步回到（并略好于）域内水平")
    ax.legend(fontsize=7.2, loc="upper left"); ax.grid(alpha=0.3, axis="y")

    # (c) 训练曲线
    ax = axs[1, 0]
    for a, col in zip(AMPS, ["#2ca02c", "#1f77b4", "#d62728"]):
        fn = os.path.join(RES, f"pinn3d_ilu5e4_ny8_{TAG[a] or 'a15'}_s3000.log".replace("_a15_", "_"))
        st, rl = [], []
        for ln in open(fn, errors="ignore"):
            if ln.startswith("["):
                parts = ln.split()
                st.append(int(parts[1].strip("]")))
                rl.append(float([p for p in parts if p.startswith("relL2=")][0].split("=")[1]))
        # tag 文件名的替换把 a15 变成 "_s3000.log"
        ax.semilogy(st, rl, "-o", ms=3, color=col, label=f"域内训练 {a}（终值 {rl[-1]:.4f}）")
    st, rl = [], []
    for ln in open(os.path.join(RES, "pinn3d_ft_a15toa30_s1500.log"), errors="ignore"):
        if ln.startswith("["):
            parts = ln.split()
            st.append(int(parts[1].strip("]")))
            rl.append(float([p for p in parts if p.startswith("relL2=")][0].split("=")[1]))
    ax.semilogy(st, rl, "-s", ms=3, color="#ff7f0e", label=f"a15→a30 微调 1500 步（{rl[-1]:.4f}）")
    st, rl = [], []
    for ln in open(os.path.join(RES, "pinn3d_ft_a15toa05_s1500.log"), errors="ignore"):
        if ln.startswith("["):
            parts = ln.split()
            st.append(int(parts[1].strip("]")))
            rl.append(float([p for p in parts if p.startswith("relL2=")][0].split("=")[1]))
    ax.semilogy(st, rl, "-v", ms=3, color="#9467bd", label=f"a15→a05 微调 1500 步（{rl[-1]:.4f}）")
    ax.axhline(M[1, 0], color="#1f77b4", ls="--", lw=1.2)
    ax.axhline(M[1, 2], color="#d62728", ls="--", lw=1.2)
    ax.text(1250, M[1, 0] * 1.13, f"a15 模型零样本→a05 = {M[1, 0]:.4f}", fontsize=7.5, color="#1f77b4")
    ax.text(600, M[1, 2] * 1.12, f"a15 模型零样本→a30 = {M[1, 2]:.4f}", fontsize=7.5, color="#d62728")
    ax.set_xlim(0, 3050); ax.set_ylim(0.02, 0.3)
    ax.set_xlabel("步数"); ax.set_ylabel("relL2（log）")
    ax.set_title("(c) 三个 amp 域内都能训下来（0.032–0.047）；零样本停在高处")
    ax.legend(fontsize=7.5, loc="upper right"); ax.grid(alpha=0.3, which="both")

    # (d) tot/sym/asym 分解
    ax = axs[1, 1]
    keys = [("a15→a05 零样本", dec[("a15", "a05")]), ("a05 域内", dec[("a05", "a05")]),
            ("a15→a30 零样本", dec[("a15", "a30")]), ("a30 域内", dec[("a30", "a30")])]
    xs = np.arange(4); w = 0.26
    for k, (lab, vals) in enumerate([("tot", 0), ("sym（y 平均）", 1), ("asym（y 非对称）", 2)]):
        ax.bar(xs + (k - 1) * w, [vv[vals] for _, vv in keys], w,
               color=["0.4", "#1f77b4", "#d62728"][k], label=lab)
        for i, (_, vv) in enumerate(keys):
            ax.text(xs[i] + (k - 1) * w, vv[vals] * 1.12, f"{vv[vals]:.3f}", ha="center", va="bottom", fontsize=7)
    ax.set_yscale("log"); ax.set_ylim(0.02, 6)
    ax.set_xticks(xs); ax.set_xticklabels([k[0] for k in keys], fontsize=8)
    ax.set_ylabel("relL2（log）")
    ax.set_title("(d) 误差分解：零样本的 y 非对称分量错得最狠")
    ax.legend(fontsize=8); ax.grid(alpha=0.3, which="both", axis="y")

    out = os.path.join(DOCS, "fig_round17_cross_amp.png")
    fig.savefig(out, dpi=140, bbox_inches="tight")
    print("saved", out)


if __name__ == "__main__":
    main()