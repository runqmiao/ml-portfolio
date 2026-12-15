#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
37b_q_projection_test.py
决定性小实验：同一个断面、同一套模态，比较两种强迫的垂向结构
  (A) 波强迫（B0，经典 CELT）
  (B) Q 强迫（台阶体积通量源项，我从 CELT_Q.m 移植）
理想地形：2000 m 平底 + 一座高斯脊（高 300 m、半宽 15 km），均匀层结 N²=8e-7。
若 (B) 底重、(A) 表强，则 Q 源项的模态投影有问题，不是物理。
"""
import numpy as np, sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from celtpy import celt

OM = 2 * np.pi / (12.4 * 3600)
N2c = 8e-7
NF, NZ, LEN = 512, 200, 200e3
x = np.linspace(0, LEN, NF)
X = 0.5 * (x[:-1] + x[1:])
Hflat = 2000.0
bump = 300.0 * np.exp(-0.5 * ((x - 0.45 * LEN) / 15e3) ** 2)
H = Hflat - bump
H[H < 500] = 500.0
z = np.linspace(0, Hflat, NZ)
N2 = np.full((NF, NZ), N2c)
A0 = np.zeros(10, complex); B0 = np.zeros(10, complex)

# (A) 波强迫：用入射内潮在深端激发（A0 非零、B0 零）
A_wave = A0.copy(); A_wave[1] = 1.0
solA = celt(H, X, A_wave, B0, N2, OM, 0.0, 0.0, x, z, nmodes=10, verbose=False)
solA["z_out"] = z
# (B) Q 强迫
QT = 20.0
solB = celt(H, X, A0, B0, N2, OM, 0.0, 1e-2, x, z, nmodes=10, Q=QT, verbose=False)
solB["z_out"] = z

def shape(sol, ikm):
    i = int(np.argmin(np.abs(x - ikm * 1e3)))
    u = np.abs(sol["u"][i])
    top = np.interp(0.02 * H[i], z, u)
    mid = np.interp(0.50 * H[i], z, u)
    bot = np.interp(0.98 * H[i], z, u)
    return dict(h=float(H[i]), top=float(top), mid=float(mid), bot=float(bot),
                ratio=float(top / bot) if bot else np.nan,
                norm=u / np.nanmax(u))

for where in (100.0, 150.0, 170.0):
    a, b = shape(solA, where), shape(solB, where)
    print(f"x={where:5.0f} km (H={a['h']:.0f} m)")
    print(f"   波强迫 A0 : 表 {a['top']:.4f} 中 {a['mid']:.4f} 底 {a['bot']:.4f}  表/底 {a['ratio']:.2f}")
    print(f"   Q 强迫    : 表 {b['top']:.4f} 中 {b['mid']:.4f} 底 {b['bot']:.4f}  表/底 {b['ratio']:.2f}")
