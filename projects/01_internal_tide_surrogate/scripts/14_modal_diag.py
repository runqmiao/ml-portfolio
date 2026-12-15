#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
14_modal_diag.py —— TJ-A1 模态分解诊断（任务 1b）

问题：标定只解释 2.2 倍，剩余 5–8 倍从哪来？
做法：
 1) 用断面 npz 里的 N²(z) 与水深，广义特征值求垂向模态（第1阶取正压，均匀 u）
    并用 c 与 CELT 输出的 c[:,列] 对照，确认模态算对
 2) 把 TJ-A1 列复振幅 |u| 最小二乘分解到各阶，得每阶幅值 |g_m|
 3) 算近底 10–58 mab 各阶贡献与能量占比 → 判断谁把近底撑到 0.19 m/s
 4) 反过来用观测 7 层做模态拟合（仅第2阶 / 第2–4阶 / 第2–5阶），
    看观测能被"纯低模态"解释到什么程度
输出：synthetic/calib/模态分解.npz 与图 synthetic/calib/模态分解.png
运行：~/anaconda3/envs/ML/bin/python scripts/14_modal_diag.py
"""
import os
import numpy as np
from scipy.linalg import eigh
from scipy.optimize import least_squares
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
z, X = d["z_out"], d["X_km"]
COL = 621          # TJ-A1，x=151.78 km
H = float(np.ravel(d["H_profile"])[COL])
N2 = d["N2_interpolated_values"][:, COL]
sel = z <= H
ucol = d["u"][COL, sel]
fin = np.isfinite(ucol)
zz = z[sel][fin]
ucol = ucol[fin]
N2f = N2[sel][fin]
n = len(zz)
dz = np.median(np.diff(zz))
dep = H - zz
print("有效层数 %d / 总 %d（首层 z=0 处 CELT 输出为 NaN，已剔除）" % (n, int(sel.sum())))

# ---------- 1 垂向模态 ----------
nz = n - 2
A = (np.diag(np.full(nz, 2 / dz**2))
     + np.diag(np.full(nz - 1, -1 / dz**2), 1)
     + np.diag(np.full(nz - 1, -1 / dz**2), -1))
B = np.diag(N2f[1:-1])
lam, V = eigh(A, B)
c = 1 / np.sqrt(np.abs(lam))

modes = [np.ones(n)]            # 阶1：正压，u 均匀
for m in range(6):
    W = np.zeros(n)
    W[1:-1] = V[:, m]
    u = np.gradient(W, dz)
    modes.append(u / np.abs(u).max())
M = np.array(modes).T           # (n, 7)，列=阶

print("模态校验：计算 c（前6阶斜压） %s" % np.round(c[:6], 4))
print("           CELT c(2:7)        %s" % np.round(d["c"][1:7, COL], 4))
print("          最大相对偏差 %.2f%%" % (100 * np.max(np.abs(c[:6] - d["c"][1:7, COL]) / d["c"][1:7, COL])))

# ---------- 2 模型列分解 ----------
ucol = d["u"][COL, sel][fin]
g, *_ = np.linalg.lstsq(M.astype(complex), ucol, rcond=None)
fit = M @ g
print("全深度重构残差/信号 %.1f%%" % (100 * np.abs(ucol - fit).max() / np.abs(ucol).max()))

MAB = np.array([10, 18, 26, 34, 42, 50, 58])
IDX = np.array([int(np.argmin(np.abs(dep - mm))) for mm in MAB])
OBS = np.array([0.01216, 0.01129, 0.01074, 0.01124, 0.01245, 0.01434, 0.01629])

contrib = np.abs(g)[:, None] * np.abs(M).T     # (7 阶, n 层)
tot = np.abs(fit)
print("\n各阶复幅值 |g_m|: %s" % np.round(np.abs(g), 4))
print("近底 7 层各阶贡献（阶0=正压, 阶1=第一斜压）")
for m in range(7):
    print("  阶%2d  %s" % (m, "  ".join("%.3f" % contrib[m, j] for j in IDX)))
print("合成:    %s" % np.round(tot[IDX], 4))
print("观测:    %s" % np.round(OBS, 4))
share = np.mean([contrib[:, j] ** 2 / np.sum(contrib[:, j] ** 2) for j in IDX], axis=0)
print("近底能量占比（按幅值平方）: %s" % np.round(share, 3))

# ---------- 2b 放大倍数与能量守恒上限 ----------
# 入射在深水端（最后一列，H≈2750 m）；TJ-A1 在其上游约 98 km
END = -1
H_in = float(np.ravel(d["H_profile"])[END])
c_in = float(d["c"][1, END])
c_here = float(d["c"][1, COL])
B0_in = float(np.abs(d["B"][1, END]))
amp_model = np.abs(g[1]) / B0_in
amp_max = np.sqrt(H_in * c_in / (H * c_here))
print("\n入射端（x=%.0f km，H=%.0f m，c=%.2f m/s）：B0[1]=%.3f"
      % (float(X[END]), H_in, c_in, B0_in))
print("第一斜压幅值放大：模型 %.2f 倍（%.3f → %.3f m/s）" % (amp_model, B0_in, np.abs(g[1])))
print("能量守恒上限 %.2f 倍（H %.0f→%.0f m，c %.2f→%.2f m/s）"
      % (amp_max, H_in, H, c_in, c_here))
print("无耗散超额放大 %.2f 倍" % (amp_model / amp_max))
obs_mean = OBS.mean()
print("\n高估总倍数 %.1f ≈ 入射偏大 %.2f × 超额放大 %.2f × 合法浅化 %.2f = %.1f"
      % (tot[IDX].mean() / obs_mean, B0_in / 0.036, amp_model / amp_max, amp_max,
         (B0_in / 0.036) * (amp_model / amp_max) * amp_max))

# ---------- 3 观测模态拟合 ----------
def ampfit(ms):
    dim = len(ms)

    def pred(p):
        a = p[:dim] + 1j * p[dim:]
        return np.abs([sum(a[k] * M[IDX[j], ms[k]] for k in range(dim)) for j in range(len(IDX))])

    p0 = np.zeros(2 * dim)
    p0[dim:] = 0.6 / np.maximum(np.abs(M[IDX][:, ms]).min(0), 1e-3)
    out = least_squares(lambda p: pred(p) - OBS, p0, method="trf", max_nfev=8000)
    return pred(out.x), out.x, out.cost

fits = {}
print()
for name, ms in (("仅斜压第2阶", [1]), ("第2–4阶", [1, 2, 3]), ("第2–5阶", [1, 2, 3, 4])):
    f, x, cost = ampfit(ms)
    rel = np.sqrt(np.mean((f - OBS) ** 2)) / OBS.mean()
    fits[name] = (f, x, rel)
    eq = [np.abs(x[k]) * np.mean(np.abs(M[IDX, ms[k]])) for k in range(len(ms))]
    print("%s：幅度 %s | 相对RMS %.1f%% | 各阶等效近底振幅 %s m/s"
          % (name, np.round(f, 4), 100 * rel, np.round(eq, 4)))

np.savez(os.path.join(OUT, "模态分解.npz"), M=M, g=g, contrib=contrib, tot=tot,
         obs=OBS, mab=MAB, share=share, dep=dep, zz=zz, c=c,
         celt_c=d["c"][:, COL])

# ---------- 4 出图 ----------
fig, ax = plt.subplots(2, 2, figsize=(14.2, 9.8))

a = ax[0, 0]
for m, col in zip(range(1, 6), ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]):
    a.plot(M[:, m], dep, lw=1.8, color=col, label="第%d阶 (c=%.2f m/s)" % (m + 1, d["c"][m, COL]))
a.axhspan(H - 58, H, color="#f1c40f", alpha=0.18)
a.invert_yaxis()
a.set_xlabel("归一化 |u| 结构"); a.set_ylabel("深度 (m)")
a.set_title("A 前 5 阶垂向结构（近底黄带=观测范围）", fontsize=12.5, loc="left")
a.legend(fontsize=8.5); a.grid(alpha=0.3)
a.set_xlim(-1.05, 1.05)

a = ax[0, 1]
a.plot(tot[IDX], MAB, "k-o", lw=2, ms=6, label="模型合成")
for m, col in zip(range(7), ["#95a5a6", "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b"]):
    if contrib[m, IDX].max() < 0.02:
        continue
    a.plot(contrib[m, IDX], MAB, "o--", lw=1.4, ms=4, color=col,
           label="阶%d 贡献" % (m + 1))
a.plot(OBS, MAB, "s", ms=9, color="#000000", label="ADCP 观测")
a.set_xscale("log")
a.set_xlabel("M2 振幅 (m/s)"); a.set_ylabel("离底高度 (mab, m)")
a.set_title("B 模型近底各阶贡献 vs 观测", fontsize=12.5, loc="left")
a.legend(fontsize=7.8, ncol=2); a.grid(alpha=0.3, which="both")

a = ax[1, 0]
lbl = ["阶%d" % (m + 1) for m in range(7)]
cols = ["#95a5a6", "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b"]
a.bar(lbl, share * 100, color=cols)
for i, v in enumerate(share * 100):
    a.text(i, v + 1, "%.1f%%" % v, ha="center", fontsize=8.5)
a.set_ylabel("近底 58 m 能量占比 (%)")
a.set_title("C 近底能量 77% 在第一斜压，不是高阶模态", fontsize=12.5, loc="left")
a.set_ylim(0, max(share * 100) * 1.22); a.grid(alpha=0.3, axis="y")

a = ax[1, 1]
a.plot(OBS, MAB, "ks", ms=9, label="观测")
for (name, (f, x, rel)), col in zip(fits.items(), ["#1f77b4", "#2ca02c", "#d62728"]):
    a.plot(f, MAB, "o-", lw=1.6, ms=5, color=col, label="%s 拟合 (RMS %.1f%%)" % (name, 100 * rel))
a.set_xscale("log")
a.set_xlabel("M2 振幅 (m/s)"); a.set_ylabel("离底高度 (mab, m)")
a.set_title("D 观测近底形状：单阶 14.6%，多阶虽到 3% 但系数病态", fontsize=12.5, loc="left")
a.legend(fontsize=8.5); a.grid(alpha=0.3, which="both")
a.text(0.02, 0.13, "仅 7 个近底点、无相位 → 多阶拟合不可解释，仅用来看形状",
       transform=a.transAxes, fontsize=8.5, color="#7a7a7a")

fig.suptitle("TJ-A1 近底高估的模态归因（标定后仍差 5–8 倍）", fontsize=16, y=0.985)
fig.text(0.5, 0.947,
         "近底能量 %.0f%% 在第一斜压、%.0f%% 在第二斜压；但第一斜压被放大 %.1f 倍"
         "（入射 %.3f → 此处 %.3f m/s），能量守恒只允许 %.2f 倍 → 超额 %.1f 倍来自无耗散近临界共振。"
         % (share[1] * 100, share[2] * 100, amp_model, B0_in, np.abs(g[1]), amp_max, amp_model / amp_max),
         ha="center", va="top", fontsize=11.2, color="#555")
fig.tight_layout(rect=[0, 0, 1, 0.895])
out_png = os.path.join(OUT, "模态分解.png")
fig.savefig(out_png, dpi=170, facecolor="white")

fig.canvas.draw()
r = fig.canvas.get_renderer()
inv = fig.transFigure.inverted()
b = lambda art: art.get_window_extent(renderer=r).transformed(inv)
note, top_ax = b(fig.texts[1]), max(b(t).y1 for t in ax.flat)
print("\n排版自检：note 下沿 %.3f / 面板标题顶 %.3f / 间距 %.3f" % (note.y0, top_ax, note.y0 - top_ax))
print("已输出:", out_png)
