#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
55_gamma_sweep.py
近临界坡度扫描（不需要人造真值）：固定“2000 m 平底 + 高斯脊”，只改脊宽，
让最大底坡的临界性 γ = slope/特征坡度 依次落在 0.5 / 0.7 / 1.0 / 1.3 / 1.6，
看线性骨架（CELT + Q 强迫）在这些地形上的形态怎么变：
  - 近底/表层振幅比（bottom intensification）
  - mode-1 能量份额
  - 斜压能量在“临界带（|γ-1|<0.3）”内占多少
  - 峰值所在 σ
输出：synthetic/physics/gamma_sweep.json + 图
"""
import os, json
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "synthetic", "physics")
import sys
sys.path.insert(0, ROOT)
from celtpy import celt

SIG = np.linspace(0.02, 0.98, 50)
OM = 1.405189028e-04
FCO = 2 * 7.2921e-5 * np.sin(np.deg2rad(20.5))
NZ = 2000
H0, RIDGE = 2000.0, 120.0        # 平底 2000 m + 120 m 高高斯脊
L_DOM = 260e3
NX = 520
Xe = np.linspace(0, L_DOM, NX + 1)          # 台阶边界
Xm = 0.5 * (Xe[:-1] + Xe[1:])
N2_TOP, N2_BOT = 1.2e-4, 4.2e-5
# 连续层结（表强底弱），映射到 z 网格
def n2_of_z(z, Hloc):
    sig = np.clip(z / np.maximum(Hloc, 1), 0, 1)
    return N2_BOT + (N2_TOP - N2_BOT) * (1 - sig) ** 3

def gamma_scale(n2b):
    return np.sqrt(max((OM ** 2 - FCO ** 2) / max(n2b - OM ** 2, 1e-12), 0))

SCALE = gamma_scale(N2_BOT)      # 近底特征坡度
print("近底特征坡度 %.4f（γ=1 对应底坡 %.4f）" % (SCALE, SCALE))

TARGETS = [0.5, 0.7, 1.0, 1.3, 1.6]

def build(width_km):
    Hc = H0 - RIDGE * np.exp(-((Xe - L_DOM / 2) / (width_km * 1e3)) ** 2)
    Hc = np.maximum(Hc, 50.0)
    return Hc

def max_slope(Hc):
    return float(np.max(np.abs(np.diff(Hc)) / np.diff(Xe)))

# 先扫宽度找到对应 γ
cands = np.linspace(3.0, 40.0, 400)
w_for = {}
for t in TARGETS:
    errs = [(abs(max_slope(build(w)) / SCALE - t), w) for w in cands]
    w_for[t] = min(errs)[1]

rows = []
for t in TARGETS:
    w = w_for[t]
    Hc = build(w)
    zout = np.linspace(0, Hc.max() * 1.001, NZ)[1:]
    N2 = np.empty((NX + 1, zout.size))
    for i in range(NX + 1):
        N2[i] = n2_of_z(zout, Hc[i])
    # Q 强迫：均匀正压通量（1 m^2/s），只关心形态
    Q = np.full(NX, 1.0)
    sol = celt(Hc, Xm, np.zeros(6), np.zeros(6), N2, OM, FCO, 0.0,
               Xm, zout, nmodes=6, cn_max=1000.0, method="march",
               verbose=False, Q=Q)
    u = sol.u                                     # (NX, NZ)
    # 投影到 σ
    L = np.full((NX, SIG.size), np.nan + 0j)
    for i in range(NX):
        Hl = np.interp(Xm[i], Xe, Hc)
        m = (zout <= Hl)
        si = zout[m] / Hl
        o = np.argsort(si)
        L[i] = (np.interp(SIG, si[o], u[i, m].real[o]) +
                1j * np.interp(SIG, si[o], u[i, m].imag[o]))
    for i in range(NX):
        bad = ~np.isfinite(L[i])
        if bad.any() and (~bad).sum() > 1:
            L[i, bad] = (np.interp(SIG[bad], SIG[~bad], L[i, ~bad].real) +
                          1j * np.interp(SIG[bad], SIG[~bad], L[i, ~bad].imag))
    amp = np.abs(L).max()
    Ln = L / amp
    a2 = np.abs(Ln) ** 2
    # 能量指标
    surf = float(np.sqrt(np.mean(a2[:, -5:])))     # σ→1 近底
    top = float(np.sqrt(np.mean(a2[:, :5])))       # σ→0 表层
    bot_ratio = surf / max(top, 1e-12)
    ecol = a2.sum(1)
    peak_sig = float(SIG[np.argmax(a2.sum(0))])
    # 临界带
    sl = np.abs(np.diff(Hc)) / np.diff(Xe)
    gam = sl / SCALE
    crit = (np.abs(gam - 1.0) < 0.30)[:NX]  # 取 NX 列对应的台阶坡度
    ecol_mid = ecol                      # (NX,)
    frac_crit = float(ecol_mid[crit].sum() / max(ecol_mid.sum(), 1e-12))
    # mode-1 份额（按 sol.A 的能量粗略 proxy：c|A|^2 H）
    w1 = float(np.abs(sol.c[0] * np.abs(sol.A[0]) ** 2 * sol.H[0]).sum() /
               max(np.abs(sol.c * np.abs(sol.A) ** 2 * sol.H[None, :]).sum(), 1e-12))
    rows.append(dict(target=t, width_km=float(w), gamma_max=float(max_slope(Hc) / SCALE),
                     bot_ratio=bot_ratio, peak_sig=peak_sig,
                     frac_energy_in_critical_band=frac_crit, mode1_share=w1,
                     amp=float(amp)))
    print("γ目标 %.1f（脊宽 %.1f km，实到 %.2f）：表/底 %.2f，峰值 σ %.2f，"
          "临界带内能量 %.1f%%，mode1 %.1f%%" %
          (t, w, rows[-1]["gamma_max"], bot_ratio, peak_sig, 100 * frac_crit, 100 * w1))

json.dump(dict(scale_slope=float(SCALE), cases=rows),
          open(os.path.join(OUT, "gamma_sweep.json"), "w"), ensure_ascii=False, indent=2)
print("已保存 gamma_sweep.json")
