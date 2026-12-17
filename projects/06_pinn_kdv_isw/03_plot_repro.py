#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""03_plot_repro.py — 路线 C 复现（arXiv:2506.14236）汇总图。"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Arial Unicode MS", "PingFang HK", "Heiti TC"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["mathtext.fontset"] = "custom"
plt.rcParams["mathtext.rm"] = "Arial Unicode MS"
plt.rcParams["mathtext.it"] = "Arial Unicode MS:italic"
plt.rcParams["mathtext.bf"] = "Arial Unicode MS:bold"

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
DOC = os.path.join(HERE, "docs")

R_TRUE, RHO_TRUE = 4.13, 0.977
R_ALT, RHO_ALT = 1.3622, 0.95575
PAPER_100 = np.array([1.548e-3, 1.377e-3, 1.734e-3, 1.237e-3, 6.574e-3])
PAPER_1000 = np.array([4.425e-4, 5.873e-4, 7.517e-4, 5.256e-4, 4.900e-4])
TESTS = ["(0.932,4.79,-0.366)", "(0.918,4.12,-0.082)", "(0.983,4.13,-0.106)",
         "(0.986,7.96,-0.102)", "(0.940,7.76,-0.256)"]

d1 = np.load(os.path.join(RES, "inv_caseb.npz"))
d2 = np.load(os.path.join(RES, "inv_caseb_init2.npz"))
o100 = np.load(os.path.join(RES, "op_100.npz"))
o1000 = np.load(os.path.join(RES, "op_1000.npz"))

fig, ax = plt.subplots(2, 3, figsize=(18, 10))

for a, d, ttl in [(ax[0, 0], d1, "(a) 反问题 run1：初值 (2.0, 0.95) → 另一支解"),
                  (ax[0, 1], d2, "(b) 反问题 run2：初值 (3.8, 0.975) → 真值支")]:
    h = d["hist"]
    a.plot(h[:, 0] / 1000, h[:, 1], "b-", label="h1/h2 估计")
    a.axhline(R_TRUE, color="b", ls="--", lw=1, label="h1/h2 真值 4.13")
    a.axhline(R_ALT, color="b", ls=":", lw=1, label="另一支 1.362")
    a.set_xlabel("迭代 (×1000)"); a.set_ylabel("h1/h2", color="b"); a.set_ylim(0.5, 5)
    a2 = a.twinx()
    a2.plot(h[:, 0] / 1000, h[:, 2], "r-", label="ρ 估计")
    a2.axhline(RHO_TRUE, color="r", ls="--", lw=1)
    a2.axhline(RHO_ALT, color="r", ls=":", lw=1)
    a2.set_ylabel("ρ = ρ2/ρ1", color="r"); a2.set_ylim(0.94, 1.0)
    a.set_title(ttl); a.grid(alpha=.3)
    h1, l1 = a.get_legend_handles_labels(); h2, l2 = a2.get_legend_handles_labels()
    a.legend(h1 + h2, l1 + l2, fontsize=7, loc="center right")

# (c) 算子学习 MAE
a = ax[0, 2]
x = np.arange(5); w = 0.2
a.bar(x - 1.5 * w, o100["mae"] * 1e3, w, label="本文 100 组")
a.bar(x - 0.5 * w, PAPER_100 * 1e3, w, label="论文 100 组")
a.bar(x + 0.5 * w, o1000["mae"] * 1e3, w, label="本文 1000 组")
a.bar(x + 1.5 * w, PAPER_1000 * 1e3, w, label="论文 1000 组")
a.set_xticks(x); a.set_xticklabels([t.replace(",", ",\n") for t in TESTS], fontsize=6)
a.set_ylabel("测试 MAE (×1e-3)"); a.set_title("(c) 解算子学习：5 组测试参数的 MAE（论文 Table 1）")
a.legend(fontsize=7); a.grid(alpha=.3)

# (d)(e) 场切片（run2 收敛到真值支）
xg = np.linspace(-20, 20, 256); tg = np.linspace(0, 4, 201)
pred = d2["pred"]; ex = d2["exact"]
a = ax[1, 0]
a.plot(xg, ex[:, 0], "k--", label="精确")
a.plot(xg, pred[:, 0], "r-", label="PINN")
a.set_title(f"(d) t=0 切片（run2，relL2={float(d2['rel_field']):.4f}）")
a.set_xlabel("x"); a.set_ylabel("η"); a.legend(fontsize=8); a.grid(alpha=.3)
a = ax[1, 1]
a.plot(tg, ex[128, :], "k--", label="精确")
a.plot(tg, pred[128, :], "r-", label="PINN")
a.set_title("(e) x≈0 时间切片"); a.set_xlabel("t"); a.set_ylabel("η")
a.legend(fontsize=8); a.grid(alpha=.3)
a = ax[1, 2]
im = a.pcolormesh(xg, tg, np.abs(pred - ex).T, cmap="viridis")
a.set_title("(f) |PINN − 精确|（run2）"); a.set_xlabel("x"); a.set_ylabel("t")
plt.colorbar(im, ax=a)

plt.tight_layout()
out = os.path.join(DOC, "fig_kdv_repro.png")
plt.savefig(out, dpi=130)
print("saved", out)