#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
13_plot_calib.py —— 入射振幅标定复核四联图
A TJ-A1 近底 10–58 mab 七层：观测 vs 模型（B0=0.10 原始 / 0.045 标定）
B 比值随高度：0.10 / 0.045 / 0.036 三档
C 入射振幅—入射能通量折算曲线，标出文献区间
D TJ-A1 全深度垂向 |u|（归一化），叠加观测七层位置
运行环境：~/anaconda3/envs/ML/bin/python
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(os.path.dirname(ROOT), "验证",
                   "section_start116_20p5_pass_TJA1_250km_1024pts_results.npz")
OUT = os.path.join(ROOT, "synthetic", "calib")
os.makedirs(OUT, exist_ok=True)

d = np.load(SRC)
u, X, z, H = d["u"], d["X_km"], d["z_out"], d["H_profile"]
i = int(np.argmin(np.abs(X - 151.76)))
Hc = H[i]
m = z <= Hc
zz, prof = z[m], np.abs(u[i, m])
fin = np.isfinite(prof)

mab = np.array([10, 18, 26, 34, 42, 50, 58])
mod = np.array([prof[np.argmin(np.abs(zz - (Hc - mm)))] for mm in mab])
obs = np.array([0.01216, 0.01129, 0.01074, 0.01124, 0.01245, 0.01434, 0.01629])

fig, ax = plt.subplots(2, 2, figsize=(14.2, 9.6))

# A 近底七层
a = ax[0, 0]
a.semilogy(mab, obs, "o-", color="#2c3e50", lw=2, ms=7, label="ADCP 观测（去正压）")
a.semilogy(mab, mod, "s-", color="#c0392b", lw=2, ms=6, label="CELT B0=0.10（原始）")
a.semilogy(mab, mod * 0.45, "^-", color="#2980b9", lw=2, ms=6, label="CELT B0=0.045（标定）")
a.set_xlabel("离底高度 (mab, m)"); a.set_ylabel("M2 振幅 (m/s，对数)")
a.set_title("A 标定把 7 层整体拉低 2.2 倍，仍高出 5–8 倍", fontsize=13, loc="left")
a.legend(fontsize=9.5); a.grid(alpha=0.3, which="both")

# B 比值
a = ax[0, 1]
for B0, c, lab in ((0.10, "#c0392b", "B0=0.10"), (0.045, "#2980b9", "B0=0.045"),
                   (0.036, "#27ae60", "B0=0.036")):
    a.plot(mab, mod * (B0 / 0.10) / obs, "o-", color=c, lw=1.8, ms=5, label=lab)
a.axhline(1, color="k", ls="-", lw=1)
a.set_yscale("log")
a.set_xlabel("离底高度 (mab, m)"); a.set_ylabel("模型 / 观测（对数）")
a.set_title("B 标定后比值 5.3–9.1，未回到 1 附近", fontsize=13, loc="left")
a.legend(fontsize=9.5); a.grid(alpha=0.3, which="both")

# C 振幅—能通量
a = ax[1, 0]
A = np.linspace(0.02, 0.11, 200)
F = 0.5 * 1027.0 * 2750.0 * 2.768 * A ** 2 / 1000.0
a.plot(A, F, color="#34495e", lw=2.2)
for lo, hi, c, lab in ((5, 10, "#27ae60", "本断面合理区间 5–10"),
                       (15, 20, "#e67e22", "脊附近 15–20"),
                       (32, 48, "#c0392b", "脊区强束 40±8")):
    a.axhspan(lo, hi, color=c, alpha=0.18)
    a.text(0.098, (lo + hi) / 2, lab, fontsize=9, color=c, ha="right")
a.plot([0.10], [39.1], "o", ms=8, color="#c0392b")
a.plot([0.045], [0.5 * 1027 * 2750 * 2.768 * 0.045 ** 2 / 1000], "o", ms=8, color="#2980b9")
a.annotate("当前 0.10 → 39 kW/m", xy=(0.10, 39.1), xytext=(0.062, 22),
           fontsize=9.5, color="#c0392b", arrowprops=dict(arrowstyle="->", color="#c0392b"))
a.annotate("标定 0.045 → 7.9 kW/m", xy=(0.045, 7.9), xytext=(0.020, 24),
           fontsize=9.5, color="#2980b9", arrowprops=dict(arrowstyle="->", color="#2980b9"))
a.set_xlabel("入射模态振幅 B0[1] (m/s)"); a.set_ylabel("入射能通量 (kW/m)")
a.set_title("C 振幅—能通量关系与文献区间", fontsize=13, loc="left")
a.grid(alpha=0.3)

# D 全深度剖面
a = ax[1, 1]
dep = Hc - zz
pf = np.where(fin, prof / np.nanmax(prof), np.nan)
a.plot(pf, dep, color="#c0392b", lw=2.2, label="CELT（归一化）")
a.plot(mod / np.nanmax(prof), Hc - (Hc - mab), "o", ms=6, color="#2980b9",
       label="近底七层所在深度")
a.axhspan(Hc - 58, Hc, color="#f1c40f", alpha=0.2)
a.annotate("近底 58 m 内模型为平线\n（观测在该处应有 mode-1 节点结构）",
           xy=(0.55, Hc - 400), fontsize=10, color="#7a5a00")
a.set_xlabel("|u| / max|u|"); a.set_ylabel("水深 (m，0 海面)")
a.set_title("D TJ-A1 垂向结构：近底无节点，模态结构与观测不符", fontsize=13, loc="left")
a.legend(fontsize=9.5, loc="lower right"); a.grid(alpha=0.3)

fig.suptitle("TJ-A1 入射振幅标定复核（CELT 线性缩放，未重跑 MATLAB）", fontsize=16, y=0.985)
fig.text(0.5, 0.947,
         "标定只解释 2.2 倍：11.8–17.8 → 5.3–8.0。剩余差距来自近底模态结构（模型近底恒 0.19 m/s），不是振幅。",
         ha="center", va="top", fontsize=11.5, color="#555")
fig.tight_layout(rect=[0, 0, 1, 0.895])
out = os.path.join(OUT, "标定复核.png")
fig.savefig(out, dpi=170, facecolor="white")

fig.canvas.draw()
r = fig.canvas.get_renderer(); inv = fig.transFigure.inverted()
def box(art):
    b = art.get_window_extent(renderer=r).transformed(inv)
    return b.y0, b.y1
note, sup = box(fig.texts[1]), box(fig.texts[0])
top_ax = max(box(a.title)[1] for a in ax.flat)
print("排版自检：note %.3f–%.3f，面板标题顶 %.3f，间距 %.3f" % (note[0], note[1], top_ax, note[0] - top_ax))
print("已输出:", out)
