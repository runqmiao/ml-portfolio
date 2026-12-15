#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
08_build_synthetic_residual.py
构造"合成残差学习"数据集：把 CELT 线性内潮解当作物理骨架，
按已知非线性形式生成修正项，作为残差网络的训练目标。

真值构造（全部由本脚本显式设定，可复现）：
    ε(x, σ) = λ(x) · |L| · L / U0          （模式自相互作用，二次型）
    λ(x)    = λ0 · exp(-((X-135 km)/35 km)²) （局地化在生成区，随断面衰减）
    Truth   = L + ε
其中 L = Re(u_LINEAR)，σ = z/H（0 海面，1 海底），U0 = 0.5 m/s 仅用于无量纲化。

输出：synthetic/residual_dataset.npz
运行环境：~/anaconda3/envs/ML/bin/python
"""
import os
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(os.path.dirname(ROOT), "验证",
                   "section_start116_20p5_pass_TJA1_250km_1024pts_results.npz")
OUTDIR = os.path.join(ROOT, "synthetic")
os.makedirs(OUTDIR, exist_ok=True)

d = np.load(SRC)
u, X, z, H = d["u"], d["X_km"], d["z_out"], d["H_profile"]
N2 = d["N2_interpolated_values"]          # (800, 1024)

NSIG = 50                                  # 归一化深度层数
sig = np.linspace(0.02, 0.98, NSIG)
U0, LAM0, X_GEN, W_GEN = 0.5, 0.12, 135.0, 35.0
GW = float(os.environ.get("GW", "0.15"))   # 修正项垂向宽度（σ 单位），敏感性测试用

nx = X.size
L = np.full((nx, NSIG), np.nan)
NN2 = np.full((nx, NSIG), np.nan)
warn = 0
for i in range(nx):
    m = z <= H[i]                          # 海底以上有效层
    if m.sum() < 3:
        warn += 1
        continue
    s_i = z[m] / H[i]
    L[i] = np.interp(sig, s_i, np.real(u[i, m]), left=np.nan, right=np.nan)
    NN2[i] = np.interp(sig, s_i, N2[m, i], left=np.nan, right=np.nan)

# 边缘列可能出现 nan，用邻近列补
for arr in (L, NN2):
    for i in range(nx):
        if np.isnan(arr[i]).any():
            bad = np.isnan(arr[i])
            arr[i, bad] = np.interp(sig[bad], sig[~bad], arr[i, ~bad])

lam = LAM0 * np.exp(-((X - X_GEN) / W_GEN) ** 2)

# 修正项的垂向结构：局地化在层结最强处（密度跃层位置随断面变化）
sig_pyc = sig[np.argmax(NN2, axis=1)]                       # 每列 σ 坐标下的跃层位置
g = np.exp(-((sig[None, :] - sig_pyc[:, None]) / GW) ** 2)
eps = lam[:, None] * g * np.abs(L) * L / U0
truth = L + eps
print("列数 %d，σ 层 %d，补 nan 列 %d" % (nx, NSIG, warn))
print("L 峰 %.3f m/s，ε 峰 %.3f m/s（占 L 峰 %.1f%%），真值峰 %.3f"
      % (np.max(np.abs(L)), np.max(np.abs(eps)),
         100 * np.max(np.abs(eps)) / np.max(np.abs(L)), np.max(np.abs(truth))))
print("λ 峰值 %.3f @ %.0f km，170 km 处 %.4f，250 km 处 %.5f"
      % (lam.max(), X[lam.argmax()], lam[np.argmin(np.abs(X - 170))], lam[-1]))

TAG = os.environ.get("TAG", "")
np.savez(os.path.join(OUTDIR, "residual_dataset%s.npz" % TAG),
         X=X, sig=sig, H=H, L=L, N2=NN2, lam=lam, eps=eps, truth=truth,
         U0=U0, LAM0=LAM0, X_GEN=X_GEN, W_GEN=W_GEN)
print("已保存:", os.path.join(OUTDIR, "residual_dataset%s.npz" % TAG))
