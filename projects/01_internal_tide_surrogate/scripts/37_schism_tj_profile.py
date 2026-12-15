#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
37_schism_tj_profile.py   (第二步：ML 环境里跑)
读 pyschism 环境抽出的 synthetic/physics/schism_tj_raw.npz，做 M2 分潮逐层分解，
再与 CELT-Q 骨架（σ=5 步平滑）同断面逐层比对。
"""
import json, os, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
OUT = os.path.join(ROOT, "synthetic", "physics")
NPZ = os.path.normpath(os.path.join(ROOT, "..", "验证",
                                    "section_start116_20p5_pass_TJA1_250km_1024pts_results.npz"))
OM = 1.405189028e-04
TJ_KM = 151.8

raw = np.load(os.path.join(OUT, "schism_tj_raw.npz"))
t, prof, sbt, H_sh = raw["t"], raw["prof"], raw["sbt"], float(raw["H"])
print(f"SCHISM 帧 {t.size}，TJ 水深 {H_sh:.0f} m，层数 {prof.shape[1]}")

ubt = prof.mean(axis=1, keepdims=True)
ubc = prof - ubt
A = np.column_stack([np.cos(OM * t), np.sin(OM * t)])
coef, *_ = np.linalg.lstsq(A, ubc, rcond=None)
amp = np.sqrt(coef[0] ** 2 + coef[1] ** 2)
print("SCHISM TJ 逐层 M2 斜压：底 %.4f  表 %.4f  表/底 %.2f  峰值层 %d"
      % (amp[0], amp[-1], amp[-1] / amp[0], int(np.argmax(amp))))

def gauss(y, sigma):
    n = int(4 * sigma) + 1
    k = np.exp(-0.5 * (np.arange(-n, n + 1) / sigma) ** 2); k /= k.sum()
    return np.convolve(np.pad(y, n, mode="edge"), k, mode="same")[n:-n]

d = np.load(NPZ)
H0 = np.asarray(d["H_profile"], float).ravel()
N2 = np.asarray(d["N2_interpolated_values"], float)
x = np.asarray(d["x_out"], float).ravel()
z = np.asarray(d["z_out"], float).ravel()
X = np.asarray(d["X_km"], float).ravel()[:-1] * 1e3
i_c = int(np.argmin(np.abs(x - TJ_KM * 1e3)))
Hs = gauss(H0, 5)
print(f"CELT 断面 TJ 水深 {Hs[i_c]:.0f} m（原始 {H0[i_c]:.0f} m）")

from celtpy import celt                     # noqa: E402
sol = celt(Hs, X, np.zeros(10, complex), np.zeros(10, complex), N2.T,
           2 * np.pi / (12.4 * 3600), 0.0, 1e-2, x, z, nmodes=10, Q=19.5,
           verbose=False)
sol["z_out"] = z
u_c = np.abs(sol["u"][i_c])
inH = z <= Hs[i_c]                          # 只取水体以内的层，深处的 0 填充不能当数据
u_c, zc_ = u_c[inH], z[inH]
sb_c = 1.0 - np.clip(zc_ / Hs[i_c], 0, 1)    # 1=表 → 0=底
ok = np.isfinite(u_c) & np.isfinite(sb_c)
u_c50 = np.interp(sbt, sb_c[ok][::-1], u_c[ok][::-1])
u_c50[~np.isfinite(u_c50)] = np.nan
print("CELT-Q(σ5) 对齐 %d 层：底 %.4f  表 %.4f  表/底 %.2f"
      % (prof.shape[1], u_c50[0], u_c50[-1], u_c50[-1] / u_c50[0]))
r = float(np.corrcoef(u_c50, amp)[0, 1])
print("剖面相关 r = %.3f ；底/底 %.3f ；表/表 %.3f"
      % (r, u_c50[0] / amp[0], u_c50[-1] / amp[-1]))

rep = dict(i_tj=int(raw["i_tj"]), x_km=float(raw["i_tj"] * float(raw["DX"])),
           nlev=int(prof.shape[1]), nt=int(t.size), H_schism=H_sh,
           H_celt=float(Hs[i_c]), sbt=[round(float(v), 4) for v in sbt],
           schism_amp_mm=[round(float(a * 1e3), 3) for a in amp],
           celt_amp_mm=[round(float(a * 1e3), 3) for a in u_c50],
           schism_bottom=float(amp[0]), schism_surface=float(amp[-1]),
           celt_bottom=float(u_c50[0]), celt_surface=float(u_c50[-1]),
           bottom_ratio_celt_over_schism=float(u_c50[0] / amp[0]),
           surface_ratio_celt_over_schism=float(u_c50[-1] / amp[-1]),
           profile_corr=r)
with open(os.path.join(OUT, "schism_tj_profile.json"), "w", encoding="utf-8") as f:
    json.dump(rep, f, ensure_ascii=False, indent=2)
np.savez(os.path.join(OUT, "schism_tj_profile.npz"), sbt=sbt, schism=amp, celt=u_c50)
print("->", os.path.join(OUT, "schism_tj_profile.json"))
