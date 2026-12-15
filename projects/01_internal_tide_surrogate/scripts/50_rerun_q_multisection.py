#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
50_rerun_q_multisection.py
用统一口径重跑 45 条断面的线性解（第 (3) 项）：
  统一层结：所有断面共用一套 N²(σ)（由 schism_2dv/ts.ic 的 T/S 换算来的 N² 剖面，
           按 TJ 水深归一成 σ 坐标后铺到每一条断面）
  Q(x) 口径：不再用“边界入射波强迫”，改用沿程正压通量强迫 Q(x)=u_bt(x)·H(x)，
           其中 u_bt(x) 取该断面原 CELT 解里的正压模态幅值 |B[0,:]|（沿程随地形变化）
  仍然只用 10 个模态、M2 频率、无粘。
输出：synthetic/multisection/sections_q.npz（同样的 (x,σ) 网格与元数据，L 换成 Q 强迫解）
"""
import os, glob
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE = os.path.dirname(ROOT)
OUT = os.path.join(ROOT, "synthetic", "multisection")
from celtpy import celt, precompute_modes

GROUPS = {
    "R": os.path.join(BASE, "R_results"),
    "L": os.path.join(BASE, "results_0.05"),
    "S": os.path.join(BASE, "S_results_k1"),
    "T": os.path.join(BASE, "25.08calculate", "outputs_0.1"),
}
NSIG, NX = 50, 128
SIG = np.linspace(0.02, 0.98, NSIG)
OM = 1.405189028e-04                       # M2
FCO = 2 * 7.2921e-5 * np.sin(np.deg2rad(20.5))
U0, LAM0, W_GEN = 1.0, 0.10, 35.0

# ---- 统一层结：来自 SCHISM ts.ic 的 N²（沿用 38 脚本算好的 N2_ic / z_up） ----
q = np.load(os.path.join(ROOT, "synthetic", "physics", "q_skeleton_schism_n2.npz"),
            allow_pickle=True)
N2ic, zup = q["N2_ic"], q["z_up"]      # N2ic: 50 层物理 N²；zup: 对应深度（向下为正）
H_tj = 2023.0
s_ic = zup / H_tj                      # σ 坐标
# 统一 N²(σ)：与 TJ 同一条剖面，铺到所有断面
N2_sig = np.interp(SIG, s_ic[::-1], N2ic[::-1], left=N2ic[0], right=N2ic[-1])
print("统一层结：N²(σ) 表 %.2e / 中 %.2e / 底 %.2e s^-2" %
      (N2_sig[0], N2_sig[NSIG // 2], N2_sig[-1]))

def load_raw(path):
    d = np.load(path)
    u, z, H, X, N2 = d["u"], d["z_out"], d["H_profile"], d["X_km"], d["N2_interpolated_values"]
    ubt = np.abs(d["B"][0, :]) if "B" in d.files else None
    if H[0] < H[-1]:
        u, H, X, ubt = u[::-1], H[::-1], X[::-1], ubt[::-1]
        N2 = N2[:, ::-1]
    s = np.abs(X - X[0])
    Lx = float(s[-1])
    return dict(u=u, z=z, H=H, s=s, Lx=Lx, ubt=ubt)

rows = []
for g, dd in GROUPS.items():
    for f in sorted(glob.glob(os.path.join(dd, "*_results.npz"))):
        try:
            r = load_raw(f)
        except Exception as e:
            print("跳过 %s（读取失败 %s）" % (os.path.basename(f), e)); continue
        rows.append((g, f, r))

def sigma_project(u, z, H, Nsig, NX):
    nx, nz = u.shape
    Lc = np.full((nx, Nsig), np.nan + 0j)
    for i in range(nx):
        m = np.isfinite(u[i]) & (z <= H[i]) & (z >= 0)
        if m.sum() < 3:
            continue
        si = z[m] / H[i]
        order = np.argsort(si)
        Lc[i] = (np.interp(SIG, si[order], u[i, m].real[order]) +
                 1j * np.interp(SIG, si[order], u[i, m].imag[order]))
    for i in range(nx):
        bad = ~np.isfinite(Lc[i])
        if bad.any() and (~bad).sum() > 1:
            Lc[i, bad] = (np.interp(SIG[bad], SIG[~bad], Lc[i, ~bad].real) +
                          1j * np.interp(SIG[bad], SIG[~bad], Lc[i, ~bad].imag))
    s_mid = np.linspace(0, np.nanmax([0]), NX)   # 占位，调用方传入
    return Lc

names, groups, Lall, Hall, sall, Lxs, ubts = [], [], [], [], [], [], []
fail = 0
for g, f, r in rows:
    s, H0, ubt = r["s"], r["H"], r["ubt"]
    Lx = r["Lx"]
    # 统一到 128 列 / 50 层
    Xm = np.linspace(0, Lx, NX + 1)              # 台阶边界（m? s 单位 km）
    Hm = np.interp(Xm, s, H0)
    if Hm.min() <= 2.0:
        Hm = np.maximum(Hm, 2.0)
    ubt_m = np.interp(0.5 * (Xm[:-1] + Xm[1:]), s, ubt)
    Q = ubt_m * 0.5 * (Hm[:-1] + Hm[1:])         # Q(x)=u_bt·H，单位 m^2/s
    # 统一层结：同一套 N²(σ)，按各列水深映射到同一套 z 网格（NZ 必须与 celt 的 Z 一致）
    Hcol = np.interp(0.5 * (Xm[:-1] + Xm[1:]) + 0, np.concatenate([[0], 0.5*(Xm[:-1]+Xm[1:]), [Lx]]),
                     np.concatenate([[Hm[0]], 0.5*(Hm[:-1]+Hm[1:]), [Hm[-1]]])) if False else None
    Hnodes = Hm
    zout = np.linspace(0.0, float(Hm.max()) * 1.001, 2000)[1:]   # 2000 层，浅端也够 10 阶
    N2 = np.empty((NX + 1, zout.size))
    for i in range(NX + 1):
        sig_i = np.clip(zout / max(float(Hnodes[i]), 2.0), SIG[0], SIG[-1])
        N2[i] = np.interp(sig_i, SIG, N2_sig)
    try:
        sol = celt(Hm, Xm[:-1],
                   0.0 * np.ones(10), 0.0 * np.ones(10),
                   N2, OM, FCO, 0.0,
                   0.5 * (Xm[:-1] + Xm[1:]), zout,
                   nmodes=10, cn_max=1000.0, method="march",
                   verbose=False, Q=Q)
    except Exception as e:
        print("跳过 %s（求解失败：%s）" % (os.path.basename(f), e)); fail += 1; continue
    uq = sol.u
    Lc = sigma_project(uq, zout, np.interp(0.5 * (Xm[:-1] + Xm[1:]), s, H0), NSIG, NX)
    if not np.all(np.isfinite(Lc)):
        print("跳过 %s（非有限）" % os.path.basename(f)); fail += 1; continue
    amp = np.abs(Lc).max()
    if not np.isfinite(amp) or amp < 1e-12:
        print("跳过 %s（幅值过小 %.3e）" % (os.path.basename(f), amp)); fail += 1; continue
    Lall.append((Lc / amp).astype(np.complex128))
    Hall.append(np.interp(0.5 * (Xm[:-1] + Xm[1:]), s, H0))
    sall.append(np.linspace(0, Lx, NX))
    Lxs.append(Lx)
    ubts.append(float(np.median(ubt)))
    names.append(os.path.basename(f).replace("_results.npz", ""))
    groups.append(g)

print("成功 %d 条，失败 %d 条" % (len(names), fail))
L = np.array(Lall); H = np.array(Hall); s = np.array(sall)
NSEC = len(names)
s = np.array(sall); Lx = np.array(Lxs)
sr = s / Lx[:, None]
Hmax = H.max(axis=1); Hn = H / Hmax[:, None]
slope = np.abs(np.gradient(H, axis=1)) / np.maximum(np.gradient(s, axis=1), 1e-9)
mask_mid = (sr >= 0.10) & (sr <= 0.90)
slope_mid = np.where(mask_mid, slope, 0.0)
s_gen = s[np.arange(NSEC), slope_mid.argmax(axis=1)]
slope_n = slope / (slope.max(axis=1, keepdims=True) + 1e-12)
amp = np.abs(L).max(axis=(1, 2))
Ln = L / amp[:, None, None]
N2log = np.repeat(np.log10(np.maximum(N2_sig, 1e-8))[None, :], NSEC, axis=0)
lgN2 = np.repeat((np.log10(np.maximum(N2_sig, 1e-8)) + 7.0)[None, :] / 3.0, NSEC, axis=0)
lam = LAM0 * np.exp(-((s - s_gen[:, None]) / W_GEN) ** 2)
g_ = SIG[None, None, :] ** 2
eps = lam[:, :, None] * g_ * np.abs(Ln) * Ln / U0
truth = Ln + eps
sig_pyc = SIG[np.argmax(N2log, axis=1)] if False else np.full(NSEC, SIG[np.argmax(N2_sig)])

np.savez(os.path.join(OUT, "sections_q.npz"),
         names=np.array(names), groups=np.array(groups), Lx=Lx, s=s, sr=sr,
         L=L, Ln=Ln, amp=amp, H=H, Hn=Hn, slope_n=slope_n, lam=lam,
         eps=eps, truth=truth, s_gen=s_gen, sig_pyc=sig_pyc,
         N2_log=N2log, lgN2=lgN2, ubt_med=np.array(ubts), SIG=SIG)
print("已保存 sections_q.npz；L 峰值 %.3f，eps 峰 %.4f" %
      (np.abs(Ln).max(), np.abs(eps).max()))
print("分组：", {g: groups.count(g) for g in set(groups)})
