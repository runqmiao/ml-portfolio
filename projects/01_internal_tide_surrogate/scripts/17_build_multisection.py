#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
17_build_multisection.py
把 R/L/S/T 四组 CELT 断面统一成同一套 (x, σ) 网格，构建"跨断面"残差学习数据集。

统一规则（每条都由本脚本显式执行，可复现）：
1. 入射端方向：以"深水端 = 入射端"判定（H[0] > H[-1] 则已是深水在首列），
   需要时整幅翻转，保证 index 0 = 深水/入射端、末列 = 浅水端。
2. 水平坐标：用 s = |X - X[0]| 作沿断面距离（部分算例 X 递减，取绝对值即可单调），
   再按相对位置 s/Lx 重采样到 NX 列。
3. 垂向：u 在海底以下为 NaN，取 z<=H 的有效层，用 z/H 归一化成 σ，
   插值到统一 σ 网格（NSIG 层，0 海面 / 1 海底）。
4. 振幅归一：各断面峰值振幅 0.09–4.2 m/s 差异极大，统一除以该断面
   |L| 峰值 amp，得到无量纲 Ln（|Ln| 峰 = 1）；学习与指标都在无量纲域完成，
   报 m/s 时再乘回 amp。入射端振幅 a1 保留为元数据/特征。
5. 合成真值（与 08 脚本同一物理形式，但生成区随断面走）：
      ε_n(x,σ) = λ(x)·g(σ)·|Ln|Ln/U0
      λ(x)     = LAM0·exp(-((s-s_gen)/W)²)，s_gen 取断面中部 80% 内最大底坡位置
      g(σ)     = exp(-((σ-σ_pyc)/GW)²)，σ_pyc 取该断面 N² 最大处
      truth_n  = Ln + ε_n

输出：synthetic/multisection/sections.npz
运行环境：~/anaconda3/envs/pyschism/bin/python
"""
import os
import glob
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE = os.path.dirname(ROOT)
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
U0, LAM0, W_GEN, GW = 1.0, 0.10, 35.0, 0.15   # U0 为无量纲化尺度（L 已按断面峰值归一）


def load_section(path):
    d = np.load(path)
    u, z, H, X, N2 = d["u"], d["z_out"], d["H_profile"], d["X_km"], d["N2_interpolated_values"]
    if H[0] < H[-1]:                      # 深水在末列 → 翻转到深水在首列
        u, H, N2, X = u[::-1], H[::-1], N2[:, ::-1], X[::-1]
    s = np.abs(X - X[0])                   # 沿断面距离，单调递增
    Lx = float(s[-1])
    nx, nz = u.shape
    Lc = np.full((nx, NSIG), np.nan + 0j)
    Nn = np.full((nx, NSIG), np.nan)
    for i in range(nx):
        m = np.isfinite(u[i]) & (z <= H[i])
        if m.sum() < 3:
            continue
        si = z[m] / H[i]
        Lc[i] = (np.interp(SIG, si, u[i, m].real, left=np.nan, right=np.nan) +
                 1j * np.interp(SIG, si, u[i, m].imag, left=np.nan, right=np.nan))
        Nn[i] = np.interp(SIG, si, np.log10(np.maximum(N2[m, i], 1e-8)),
                          left=np.nan, right=np.nan)
    for i in range(nx):                    # 个别列两端 nan，沿 σ 内插补齐
        bad = ~np.isfinite(Lc[i]) | ~np.isfinite(Nn[i])
        if bad.any() and (~bad).sum() > 1:
            Lc[i, bad] = (np.interp(SIG[bad], SIG[~bad], Lc[i, ~bad].real) +
                          1j * np.interp(SIG[bad], SIG[~bad], Lc[i, ~bad].imag))
            Nn[i, bad] = np.interp(SIG[bad], SIG[~bad], Nn[i, ~bad])
    si = np.linspace(0, Lx, NX)
    Li = np.empty((NX, NSIG), dtype=complex)
    Ni = np.empty((NX, NSIG))
    for j in range(NSIG):
        Li[:, j] = np.interp(si, s, Lc[:, j].real) + 1j * np.interp(si, s, Lc[:, j].imag)
        Ni[:, j] = np.interp(si, s, Nn[:, j])
    Hi = np.interp(si, s, H)
    return dict(name=os.path.basename(path).replace("_results.npz", ""),
                Lx=float(Lx), s=si, L=Li, N2=Ni, H=Hi)


names, groups, Lxs, Lall, Nall, Hall, sall = [], [], [], [], [], [], []
for g, d in GROUPS.items():
    for f in sorted(glob.glob(os.path.join(d, "*_results.npz"))):
        try:
            sec = load_section(f)
        except Exception as e:
            print("跳过 %s: %s" % (os.path.basename(f), e)); continue
        if not np.all(np.isfinite(sec["L"])):
            print("跳过 %s: 存在非有限值" % os.path.basename(f)); continue
        names.append(sec["name"]); groups.append(g); Lxs.append(sec["Lx"])
        Lall.append(sec["L"]); Nall.append(sec["N2"]); Hall.append(sec["H"]); sall.append(sec["s"])

L = np.array(Lall); N2 = np.array(Nall); H = np.array(Hall); s = np.array(sall)
NSEC = len(names)

a1 = np.abs(L[:, :3, :]).max(axis=(1, 2))          # 入射端振幅（元数据）
amp = np.abs(L).max(axis=(1, 2))                   # 断面峰值振幅：用于归一
Ln = L / amp[:, None, None]
Lx = np.array(Lxs); sr = s / Lx[:, None]

Hmax = H.max(axis=1)
Hn = H / Hmax[:, None]
slope = np.abs(np.gradient(H, axis=1)) / np.maximum(np.gradient(s, axis=1), 1e-9)
mask_mid = (sr >= 0.10) & (sr <= 0.90)
slope_mid = np.where(mask_mid, slope, 0.0)
s_gen = s[np.arange(NSEC), slope_mid.argmax(axis=1)]
slope_n = slope / (slope.max(axis=1, keepdims=True) + 1e-12)

lam = LAM0 * np.exp(-((s - s_gen[:, None]) / W_GEN) ** 2)
lgN2 = (N2 + 7.0) / 3.0
sig_pyc = SIG[np.argmax(N2, axis=2)]
# 垂向权重：一阶内潮流速近底增强（u ∝ dW/dz，海面为零、近底最大），
# 故用 g(σ)=σ² 而不是 08 脚本里的"跃层局地化"，避免把修正项放到近表层。
g = SIG[None, None, :] ** 2
eps = lam[:, :, None] * g * np.abs(Ln) * Ln / U0
truth = Ln + eps

print("断面数 %d（R %d / L %d / S %d / T %d）" %
      (NSEC, groups.count("R"), groups.count("L"), groups.count("S"), groups.count("T")))
print("断面长度 %.0f–%.0f km；Hmax %.0f–%.0f m" % (Lx.min(), Lx.max(), Hmax.min(), Hmax.max()))
print("峰值振幅 amp %.2f–%.2f m/s；入射振幅 a1 %.3f–%.3f m/s；|Ln| 峰 %.2f"
      % (amp.min(), amp.max(), a1.min(), a1.max(), np.abs(Ln).max()))
print("ε 峰 %.4f（占 |Ln| 峰 %.1f%%）" % (np.abs(eps).max(),
      100 * np.abs(eps).max() / np.abs(Ln).max()))
print("生成区位置 s_gen/Lx 中位 %.2f（四分位 %.2f–%.2f）"
      % (np.median(s_gen / Lx), *np.percentile(s_gen / Lx, [25, 75])))

np.savez(os.path.join(OUT, "sections.npz"),
         names=np.array(names), groups=np.array(groups), Lx=Lx, s=s, sr=sr, sig=SIG,
         L=L, Ln=Ln, a1=a1, amp=amp, N2=N2, lgN2=lgN2, H=H, Hn=Hn, slope_n=slope_n,
         lam=lam, g=g, eps=eps, truth=truth, s_gen=s_gen, sig_pyc=sig_pyc,
         U0=U0, LAM0=LAM0, W_GEN=W_GEN, GW=GW)
print("已保存:", os.path.join(OUT, "sections.npz"))
