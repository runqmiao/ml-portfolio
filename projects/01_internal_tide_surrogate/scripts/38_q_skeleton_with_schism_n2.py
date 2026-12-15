#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
38_q_skeleton_with_schism_n2.py
把 SCHISM 2DV 算例的真实层结（ts.ic 的 T/S 剖面 → N²）喂给 CELT-Q 骨架，
再与 SCHISM 在 TJ 的逐层 M2 剖面比。这是判"结构对不对"的正确比法：
上一步的骨架用的是参考 npz 里常数 N²=7.9e-7，两边根本不是同一片海。

用 pyschism 环境跑（有 netCDF4 + seawater）。
"""
import os, sys, json
import numpy as np
import seawater as sw

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
CASE = os.path.join(ROOT, "schism_2dv")
OUT = os.path.join(ROOT, "synthetic", "physics")
NPZ = os.path.normpath(os.path.join(ROOT, "..", "验证",
                                    "section_start116_20p5_pass_TJA1_250km_1024pts_results.npz"))

# ---- 1) ts.ic -> N²(z) ----
raw = np.genfromtxt(os.path.join(CASE, "ts.ic"), skip_header=1)
z_ic = raw[:, 1]                 # 负值，底 → 0 表
T, S = raw[:, 2], raw[:, 3]
p = -z_ic / 10.0                  # dbar（近似：1 dbar ≈ 1 m 时用 /10? seawater 用 dbar，1 m≈1 dbar → 用 -z）
p = np.abs(z_ic)                  # dbar
rho = sw.dens(S, T, p)            # 位势密度近似（用就地密度也可，差 <0.1%）
z_up = -z_ic                      # 离底深度（0 在底）
g, rho0 = 9.81, 1000.0
drho_dz = np.gradient(rho, z_up)  # z 向上
N2_ic = g / rho0 * drho_dz
N2_ic = np.clip(N2_ic, 1e-6, None)   # 去掉不稳定点
print("层结：N² 范围 %.2e ~ %.2e s⁻²（N %.1e~%.1e rad/s，M2 ω=1.4e-4）"
      % (N2_ic.min(), N2_ic.max(), np.sqrt(N2_ic.min()), np.sqrt(N2_ic.max())))
print("最大 N² 所在深度 %.0f m（自表层起；全深 %.0f m）" % (z_up[np.argmax(N2_ic)], z_up.max()))
print("ω²/N² 最小值 = %.3f（>1 表示该深度 M2 无法传播）"
      % (1.405189028e-4 ** 2 / N2_ic.max()))

# ---- 2) 喂给 CELT ----
d = np.load(NPZ)
H0 = np.asarray(d["H_profile"], float).ravel()
x = np.asarray(d["x_out"], float).ravel()
z = np.asarray(d["z_out"], float).ravel()
X = np.asarray(d["X_km"], float).ravel()[:-1] * 1e3
OM = 2 * np.pi / (12.4 * 3600)
TJ_KM = 151.8
i_c = int(np.argmin(np.abs(x - TJ_KM * 1e3)))

def gauss(y, sigma):
    n = int(4 * sigma) + 1
    k = np.exp(-0.5 * (np.arange(-n, n + 1) / sigma) ** 2); k /= k.sum()
    return np.convolve(np.pad(y, n, mode="edge"), k, mode="same")[n:-n]

Hs = gauss(H0, 5)
# 把 ts.ic 的 N²（函数 of 离底高度）插到 z 网格：z 是自表面的深度 -> 离底高度 = H_i - z
Hmax = float(z.max())
# ts.ic 自底向上排列：z_up 是递减的（3149→0），np.interp 需要升序，
# 所以翻成 "自表层向下" 的深度序列再插值
d_asc = (-z_ic)[::-1]
N2_asc = N2_ic[::-1]
N2_new = np.interp(z, d_asc, N2_asc, left=N2_asc[0], right=N2_asc[-1])
N2_all = np.tile(N2_new[:, None], (1, H0.size)).T     # (nsec, Nz)，列 = z 网格
print("喂给 CELT 的 N²：表 %.2e  底 %.2e" % (N2_all[0, 0], N2_all[0, -1]))

from celtpy import celt                    # noqa: E402
sol = celt(Hs, X, np.zeros(10, complex), np.zeros(10, complex), N2_all, OM,
           0.0, 1e-2, x, z, nmodes=10, Q=19.5, verbose=False)
sol["z_out"] = z
u = np.abs(sol["u"][i_c])
inH = z <= Hs[i_c]
print("新层结 Q 骨架 TJ：表 %.4f  中 %.4f  底 %.4f  表/底 %.2f"
      % (np.interp(0.02 * Hs[i_c], z[inH], u[inH]),
         np.interp(0.5 * Hs[i_c], z[inH], u[inH]),
         np.interp(0.98 * Hs[i_c], z[inH], u[inH]),
         np.interp(0.02 * Hs[i_c], z[inH], u[inH]) / np.interp(0.98 * Hs[i_c], z[inH], u[inH])))
A = np.abs(sol["A"][1:, i_c]); w = A ** 2
print("模态分布：mode1 %.1f%%，峰值模态 %d" % (100 * w[0] / w.sum(), int(np.argmax(A)) + 1))

# ---- 3) 与 SCHISM TJ 剖面比 ----
sp = os.path.join(OUT, "schism_tj_profile.npz")
if os.path.exists(sp):
    q = np.load(sp)
    sbt, sch = q["sbt"], q["schism"]
    ok = inH & np.isfinite(u)
    sb_c = 1.0 - np.clip(z[ok] / Hs[i_c], 0, 1)
    u50 = np.interp(sbt, sb_c[::-1], u[ok][::-1])
    r = float(np.corrcoef(u50, sch)[0, 1])
    print("与 SCHISM 逐层剖面：r = %.3f；表/表 %.2f；底/底 %.2f"
          % (r, u50[-1] / sch[-1], u50[0] / sch[0]))
    np.savez(os.path.join(OUT, "q_skeleton_schism_n2.npz"), sbt=sbt, schism=sch, celt_n2=u50,
             N2_ic=N2_ic, z_up=z_up)
    json.dump(dict(profile_corr=r, surface_ratio=float(u50[-1] / sch[-1]),
                   bottom_ratio=float(u50[0] / sch[0]),
                   N2_min=float(N2_ic.min()), N2_max=float(N2_ic.max())),
              open(os.path.join(OUT, "q_skeleton_schism_n2.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
else:
    print("（还没跑 37 的 SCHISM 剖面，先只报骨架自身结构）")
