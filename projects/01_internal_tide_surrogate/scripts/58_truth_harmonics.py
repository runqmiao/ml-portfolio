#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
58_truth_harmonics.py
对 schism_2dv_truth / schism_2dv_truth_sponge 做调和分析：
  - 去掉正压（按层厚加权垂向平均），得斜压 u
  - 拟合 M2 (σ) 与 M4 (2σ)：近底/中层/表层振幅、M4/M2 比、相位锁 cos(2φ2-φ4)
  - 水面 M2 振幅沿程包络（判断驻波/反射）
用法：~/anaconda3/envs/pyschism/bin/python scripts/58_truth_harmonics.py [算例名]
      默认 schism_2dv_truth
"""
import os, sys, glob, json
import numpy as np
import netCDF4 as nc

HERE = os.path.dirname(os.path.abspath(__file__)); PROJ = os.path.dirname(HERE)
CASE_NAME = sys.argv[1] if len(sys.argv) > 1 else "schism_2dv_truth"
CASE = os.path.join(PROJ, CASE_NAME)
OUTD = os.path.join(CASE, "outputs")
OM = 1.405189028e-04          # M2 角频率
WIN_DAYS = 5.0                # 分析窗（末尾 5 天）
TJ_KM = 151.8

# 网格：nx=251, ny=2，节点按 j*nx+i
lines = open(os.path.join(CASE, "hgrid.gr3")).read().split("\n")
ne, nn = map(int, lines[1].split()); nx = nn // 2
h = np.array([float(lines[2 + i].split()[3]) for i in range(nx)])
xs = np.arange(nx) * 1.0       # 建网格时 DX=1 km，列号即公里

ts, ele, uu, zc = [], [], [], []
skipped = 0
for f in sorted(glob.glob(os.path.join(OUTD, "schout_*.nc"))):
    try:
        d = nc.Dataset(f)
        if d.variables["time"].shape[0] < 1:
            d.close(); skipped += 1; continue
        ts.append(float(d.variables["time"][0]))
        ele.append(np.array(d.variables["elev"][0]).astype(float))
        uu.append(np.array(d.variables["hvel"][0, :, :, 0]).astype(float))
        zc.append(np.array(d.variables["zcor"][0]).astype(float))
        d.close()
    except Exception:
        skipped += 1
t = np.array(ts) / 86400.0
ele, uu, zc = np.array(ele), np.array(uu), np.array(zc)
order = np.argsort(t); t, ele, uu, zc = t[order], ele[order], uu[order], zc[order]
print("算例 %s：可用帧 %d（跳过 %d），时间 %.2f–%.2f 天，层数 %d"
      % (CASE_NAME, len(t), skipped, t[0], t[-1], uu.shape[2]))

ele = ele[:, :nx]; uu = uu[:, :nx, :]; zc = zc[:, :nx, :]

# 层厚：zcor[k] = 第 k 层顶面，底界面 = -H
dz = np.diff(np.concatenate([(-h)[None, :, None] * np.ones((t.size, 1, 1)), zc], axis=2), axis=2)
print("层厚检查：最小 %.1f m，Σdz-H 最大偏差 %.2f m" % (dz.min(), np.abs(dz.sum(2) - h[None, :]).max()))

H = dz.sum(axis=2)
ubt = (uu * dz).sum(axis=2) / H
ubc = uu - ubt[:, :, None]

sel = t >= (t[-1] - WIN_DAYS)
tt = t[sel] * 86400.0

def fit_batch(Y, omega):
    """Y: (n, ...)，返回 amp/pha，形状与 Y[0] 相同"""
    c, s = np.cos(omega * tt), np.sin(omega * tt)
    A = np.stack([np.ones_like(tt), c, s], axis=1)           # (n,3)
    Pinv = np.linalg.pinv(A)                                 # (3,n)
    Yf = Y[sel].reshape(sel.sum(), -1)
    coef = Pinv @ Yf                                         # (3, N)
    amp = np.hypot(coef[1], coef[2]).reshape(Y.shape[1:])
    pha = np.arctan2(coef[2], coef[1]).reshape(Y.shape[1:])
    return amp, pha

amp_u2, pha_u2 = fit_batch(ubc, OM)
amp_u4, pha_u4 = fit_batch(ubc, 2 * OM)
amp_e2, pha_e2 = fit_batch(ele, OM)

tj = int(np.argmin(np.abs(xs - TJ_KM)))
print("\n== TJ 第 %d 列（x=%.0f km，H=%.0f m，分析窗 %.1f 天）==" % (tj, xs[tj], h[tj], WIN_DAYS))
for nm, k in [("近底(第3层)", 2), ("中层", (uu.shape[2] - 1) // 2), ("表层", -1)]:
    m2, m4 = amp_u2[tj, k], amp_u4[tj, k]
    ang = np.degrees(2 * pha_u2[tj, k] - pha_u4[tj, k])
    print("%s：斜压 M2 %.4f，M4 %.4f，M4/M2 %.1f%%，相位锁 cos=%.2f（%.0f°）"
          % (nm, m2, m4, 100 * m4 / m2, np.cos(np.radians(ang)), ang))
print("水面 M2 振幅：TJ %.3f m，全段 %.3f–%.3f m，包络起伏比 %.2f"
      % (amp_e2[tj], amp_e2.min(), amp_e2.max(), amp_e2.max() / max(amp_e2.min(), 1e-9)))

out = os.path.join(PROJ, "synthetic", "physics", "harmonics_%s.json" % CASE_NAME)
json.dump(dict(case=CASE_NAME, n_frames=int(len(t)), t_span=[float(t[0]), float(t[-1])],
               tj_col=int(tj), x_km=float(xs[tj]), H_m=float(h[tj]),
               amp_u2=amp_u2.tolist(), amp_u4=amp_u4.tolist(),
               pha_u2=pha_u2.tolist(), pha_u4=pha_u4.tolist(),
               amp_e2=amp_e2.tolist(), x_km_cols=xs.tolist(), H_cols=h.tolist()), open(out, "w"))
np.savez(out.replace(".json", ".npz"), amp_u2=amp_u2, amp_u4=amp_u4, pha_u2=pha_u2,
         pha_u4=pha_u4, amp_e2=amp_e2, x_km=xs, H=h, t=t)
print("\n已保存 synthetic/physics/harmonics_%s.json/.npz" % CASE_NAME)
