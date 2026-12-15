#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
17_build_multisection.py
把 R/L/S/T 四组 CELT 断面统一成同一套 (x, σ) 网格，构建跨断面残差学习数据集。

统一规则（每一条都由本脚本显式执行，可复现）：
1. 入射端方向：以"深水端 = 入射端"判定（H[0] > H[-1] 则已是深水在首列），
   需要时整幅翻转，保证 index 0 = 深水/入射端、index NX-1 = 浅水端。
2. 垂向：u 在海底以下为 NaN，按 z<=H 取有效层，用 z/H 归一化成 σ，
   插值到统一 σ 网格（NSIG 层，0 海面 / 1 海底）。
3. 水平：各断面长度 175–437 km 不等，按相对位置 x/Lx 重采样到 NX 列。
4. 合成真值（与 08 脚本同一物理形式）：
      ε(x,σ) = λ(x)·g(σ)·|L|L/U0
      λ(x)   = LAM0·exp(-((x-x_gen)/W)²)，x_gen 取该断面最大底坡位置
      g(σ)   = exp(-((σ-σ_pyc)/GW)²)，σ_pyc 取该断面 N² 最大处
   即"非线性生成区在地形最陡处、垂向局地化在跃层"，而不是把所有断面都钉在 135 km。

输出：synthetic/multisection/sections.npz
运行环境：~/anaconda3/envs/pyschism/bin/python（需读 npz，不需要 torch）
"""
import os
import glob
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE = os.path.dirname(ROOT)                       # .../new
OUT = os.path.join(ROOT, "synthetic", "multisection")
os.makedirs(OUT, exist_ok=True)

GROUPS = {
    "R": os.path.join(BASE, "R_results"),
    "L": os.path.join(BASE, "results_0.05"),
    "S": os.path.join(BASE, "S_results_k1"),
    "T": os.path.join(BASE, "25.08calculate", "outputs_0.1"),
}
NSIG, NX = 50, 128
SIG = np.linspace(0.02, 0.98, NSIG)
U0, LAM0, W_GEN, GW = 0.5, 0.12, 35.0, 0.15   # km / σ

def load_section(path):
    d = np.load(path)
    u, z, H, X, N2 = d["u"], d["z_out"], d["H_profile"], d["X_km"], d["N2_interpolated_values"]
    if H[0] < H[-1]:            # 深水在末列 → 翻转成深水在首列
        u, H, X = u[::-1], H[::-1], X[::-1]
        N2 = N2[:, ::-1]
    nx, nz = u.shape
    Lc = np.full((nx, NSIG), np.nan + 0j)
    Nn = np.full((nx, NSIG), np.nan)
    for i in range(nx):
        m = np.isfinite(u[i]) & (z <= H[i])
        if m.sum() < 3:
            continue
        s = z[m] / H[i]
        Lc[i] = (np.interp(SIG, s, u[i, m].real, left=np.nan, right=np.nan) +
                 1j * np.interp(SIG, s, u[i, m].imag, left=np.nan, right=np.nan))
        Nn[i] = np.interp(SIG, s, np.log10(np.maximum(N2[m, i], 1e-8)),
                          left=np.nan, right=np.nan)
    # 个别列在边界出 nan：沿 σ 用邻近值补
    for arr in (Lc, Nn):
        for i in range(nx):
            bad = ~np.isfinite(arr[i].real if arr is Lc else arr[i])
            if bad.any() and (~bad).sum() > 1:
                if arr is Lc:
                    arr[i, bad] = (np.interp(SIG[bad], SIG[~bad], arr[i, ~bad].real) +
                                   1j * np.interp(SIG[bad], SIG[~bad], arr[i, ~bad].imag))
                else:
                    arr[i, bad] = np.interp(SIG[bad], SIG[~bad], arr[i, ~bad])
    xr = (X - X[0])
    xi = np.linspace(0, xr[-1], NX)
    Li = np.empty((NX, NSIG), dtype=complex)
    Ni = np.empty((NX, NSIG))
    for j in range(NSIG):
        Li[:, j] = (np.interp(xi, xr, Lc[:, j].real) + 1j * np.interp(xi, xr, Lc[:, j].imag))
        Ni[:, j] = np.interp(xi, xr, Nn[:, j])
    Hi = np.interp(xi, xr, H)
    return dict(name=os.path.basename(path).replace("_results.npz", ""), Lx=xr[-1],
                L=Li, N2=Ni, H=Hi, x=xi)

names, groups, Lxs, Lall, Nall, Hall, xall = [], [], [], [], [], [], []
for g, d in GROUPS.items():
    for f in sorted(glob.glob(os.path.join(d, "*.npz"))):
        try:
            s = load_section(f)
        except Exception as e:
            print("跳过 %s: %s" % (f, e)); continue
        if not np.all(np.isfinite(s["L"])):
            print("跳过 %s: 仍有非有限值" % f); continue
        names.append(s["name"]); groups.append(g); Lxs.append(s["Lx"])
        Lall.append(s["L"]); Nall.append(s["N2"]); Hall.append(s["H"]); xall.append(s["x"])

L = np.array(Lall); N2 = np.array(Nall); H = np.array(Hall); x = np.array(xall)
xr = x / np.array(Lxs)[:, None]                  # 相对位置 0–1
Hmax = H.max(axis=1)
Hn = H / Hmax[:, None]
slope = np.abs(np.gradient(H, axis=1)) / np.gradient(x, axis=1)   # 底坡
slope_n = slope / (slope.max(axis=1, keepdims=True) + 1e-12)
x_gen = x[np.arange(len(x)), slope.argmax(axis=1)]

lam = LAM0 * np.exp(-((x - x_gen[:, None]) / W_GEN) ** 2)
lgN2 = (N2 + 7.0) / 3.0                           # log10 N² 归一（同 09 脚本）
sig_pyc = SIG[np.argmax(N2, axis=2)]               # (Nsec, NX)
g = np.exp(-((SIG[None, None, :] - sig_pyc[:, :, None]) / GW) ** 2)
eps = lam[:, :, None] * g * np.abs(L) * L / U0
truth = L + eps

print("断面数 %d（R %d / L %d / S %d / T %d）" %
      (len(names), groups.count("R"), groups.count("L"), groups.count("S"), groups.count("T")))
print("断面长度 %.0f–%.0f km；Hmax %.0f–%.0f m；|L| 峰 %.3f m/s；ε 峰 %.3f m/s（占 |L| 峰 %.1f%%）"
      % (min(Lxs), max(Lxs), Hmax.min(), Hmax.max(), np.abs(L).max(),
         np.abs(eps).max(), 100 * np.abs(eps).max() / np.abs(L).max()))
print("x_gen 位置（km，从深水端起）：" + ", ".join("%s %.0f" % (n, v) for n, v in zip(names[:8], x_gen[:8])))

np.savez(os.path.join(OUT, "sections.npz"),
         names=np.array(names), groups=np.array(groups), Lx=np.array(Lxs),
         x=x, xr=xr, sig=SIG, L=L, N2=N2, H=H, Hn=Hn, slope_n=slope_n,
         lam=lam, g=g, eps=eps, truth=truth, U0=U0, LAM0=LAM0, W_GEN=W_GEN, GW=GW,
         sig_pyc=sig_pyc, x_gen=x_gen, lgN2=lgN2)
print("已保存:", os.path.join(OUT, "sections.npz"))
