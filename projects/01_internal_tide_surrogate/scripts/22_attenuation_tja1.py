#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
22_attenuation_tja1.py
带 u_bc 的 TJ-A1 断面 2DV 算例跑完后，算沿断面 M2 振幅与衰减，和 CELT 线性解对比。

做法：
1. 取每帧 row0（第 1 行节点）逐 x 的流速；用近底层（zcor 底部往上第 6 层）与表层两档；
2. 对每个 x 做 M2 调和拟合（最小二乘 A cos(ωt)+B sin(ωt)），得振幅与相位；
3. 与 npz 里 CELT 线性解同位置的同层振幅对比，算沿程相对衰减 dB / 每 100 km；
4. 输出 attenuation.json + 四联图。

运行环境：~/anaconda3/envs/pyschism/bin/python
"""
import os
import glob
import re
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from netCDF4 import Dataset

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CASE = os.path.join(ROOT, "schism_2dv")
OUT = os.path.join(ROOT, "synthetic", "physics")
NPZ = os.path.normpath(os.path.join(ROOT, "..", "验证",
                                    "section_start116_20p5_pass_TJA1_250km_1024pts_results.npz"))
OMEGA_M2 = 1.405189028e-04
LEVEL_NEAR_BOT, LEVEL_SURF = 5, -1          # zcor: 0=海底, 49=海面

def frames():
    fs = glob.glob(os.path.join(CASE, "outputs", "schout_*.nc"))
    fs.sort(key=lambda p: int(re.findall(r"_(\d+)\.nc", p)[0]))
    out = []
    for f in fs:
        try:
            d = Dataset(f)
            t = float(np.ravel(d["time"][:])[0])
            out.append((t, f))
            d.close()
        except Exception:
            pass
    out.sort()
    return out

fr = frames()
print("可用帧 %d，时间 %.2f–%.2f 天" % (len(fr), fr[0][0] / 86400, fr[-1][0] / 86400))

t_all, u_nb, u_sf, eta = [], [], [], []
for t, f in fr:
    d = Dataset(f)
    hv = np.array(d["hvel"][:]).squeeze()
    el = np.array(d["elev"][:]).squeeze()
    d.close()
    nx = hv.shape[0] // 2
    t_all.append(t)
    u_nb.append(hv[:nx, LEVEL_NEAR_BOT, 0])
    u_sf.append(hv[:nx, LEVEL_SURF, 0])
    eta.append(el[:nx])
t_all = np.array(t_all)
u_nb = np.array(u_nb); u_sf = np.array(u_sf); eta = np.array(eta)
print("网格列数 %d" % u_nb.shape[1])

def harm(sig):
    A = np.column_stack([np.cos(OMEGA_M2 * t_all), np.sin(OMEGA_M2 * t_all)])
    coef, *_ = np.linalg.lstsq(A, sig, rcond=None)          # (2, nx)
    amp = np.sqrt(coef[0] ** 2 + coef[1] ** 2)
    pha = np.degrees(np.arctan2(-coef[1], coef[0]))
    return amp, pha, coef

amp_nb, pha_nb, _ = harm(u_nb)
amp_sf, pha_sf, _ = harm(u_sf)
amp_eta, pha_eta, _ = harm(eta)

d = np.load(NPZ)
Hp = d["H_profile"].astype(float); Xkm = d["X_km"].astype(float)
u = d["u"]; z = d["z_out"]
nx_model = amp_nb.shape[0]

def celt_profile(sig_frac):
    """把 CELT 线性解插到 σ=sig_frac 处，返回沿 x 的复振幅"""
    out = np.full(u.shape[0], np.nan + 0j)
    for i in range(u.shape[0]):
        m = np.isfinite(u[i]) & (z <= Hp[i])
        s = z[m] / Hp[i]
        out[i] = (np.interp(sig_frac, s, u[i, m].real, left=np.nan, right=np.nan) +
                  1j * np.interp(sig_frac, s, u[i, m].imag, left=np.nan, right=np.nan))
    return out

sig_nb = 1.0 - (LEVEL_NEAR_BOT + 0.5) / 50.0
sig_sf = 0.01
celt_nb = celt_profile(sig_nb)
celt_sf = celt_profile(sig_sf)

# 把模型 x 映射到 km：模型 x = i*DX，总长 = Xkm[-1]
DX = Xkm[-1] / (nx_model - 1)
xm = np.arange(nx_model) * DX
celt_nb_i = np.interp(xm, Xkm, np.abs(celt_nb))
celt_sf_i = np.interp(xm, Xkm, np.abs(celt_sf))

result = dict(n_frames=int(len(fr)), t_span_days=[float(t_all[0] / 86400), float(t_all[-1] / 86400)],
              dx_m=float(DX), n_cols=int(nx_model), level_near_bottom=LEVEL_NEAR_BOT,
              level_surface=LEVEL_SURF)

def series_desc(a, b):
    """a: 模型振幅, b: CELT 振幅；返回峰值位置、端值比、每 100 km 的 dB 衰减"""
    idx = np.where(np.isfinite(a) & np.isfinite(b))[0]
    ap, bp = a[idx], b[idx]
    xp = xm[idx]
    peak = int(np.argmax(ap))
    r_end = float(ap[-1] / ap[0]) if ap[0] > 0 else np.nan
    db = float(20 * np.log10(ap[-1] / ap[0])) if ap[0] > 0 and ap[-1] > 0 else np.nan
    per100 = db / (xp[-1] / 100.0) if xp[-1] > 0 else np.nan
    return dict(peak_km=float(xp[peak]), peak_amp=float(ap[peak]),
                amp_start=float(ap[0]), amp_end=float(ap[-1]),
                ratio_end_start=r_end, db_total=db, db_per_100km=per100,
                celt_peak_km=float(xp[int(np.argmax(bp))]), celt_peak_amp=float(bp.max()))

result["near_bottom"] = series_desc(amp_nb, celt_nb_i)
result["surface"] = series_desc(amp_sf, celt_sf_i)
result["eta"] = dict(amp_min=float(amp_eta.min()), amp_max=float(amp_eta.max()),
                     amp_mean=float(amp_eta.mean()), pha_range=[float(pha_eta.min()), float(pha_eta.max())])
json.dump(result, open(os.path.join(OUT, "attenuation_tja1.json"), "w"), ensure_ascii=False, indent=2)
print(json.dumps(result, ensure_ascii=False, indent=2))

# ---------------- 图 ----------------
plt.rcParams.update({"font.size": 9, "axes.linewidth": 0.8,
                     "font.sans-serif": ["Heiti SC", "Songti SC", "DejaVu Sans"],
                     "axes.unicode_minus": False})
fig = plt.figure(figsize=(13, 9))
ax = fig.add_subplot(2, 2, 1)
ax.plot(xm, amp_nb * 100, color="#2E6DA4", lw=1.8, label="SCHISM M2（近底层）")
ax.plot(xm, celt_nb_i * 100, color="#C0504D", lw=1.5, ls="--", label="CELT 线性（同层）")
ax.set_xlabel("沿断面距离 (km)"); ax.set_ylabel("M2 流速振幅 (cm/s)")
ax.set_title("A  近底层 M2 振幅沿断面", loc="left", fontweight="bold")
ax.legend(fontsize=8); ax.grid(alpha=0.25)

ax = fig.add_subplot(2, 2, 2)
ax.plot(xm, amp_sf * 100, color="#2E6DA4", lw=1.8, label="SCHISM M2（表层）")
ax.plot(xm, celt_sf_i * 100, color="#C0504D", lw=1.5, ls="--", label="CELT 线性（表层）")
ax.set_xlabel("沿断面距离 (km)"); ax.set_ylabel("M2 流速振幅 (cm/s)")
ax.set_title("B  表层 M2 振幅沿断面", loc="left", fontweight="bold")
ax.legend(fontsize=8); ax.grid(alpha=0.25)

ax = fig.add_subplot(2, 2, 3)
ax.plot(xm[1:], 20 * np.log10(np.maximum(amp_nb[1:], 1e-6) / amp_nb[1]),
        color="#2E6DA4", lw=1.6, label="SCHISM 相对首列 dB")
ax.plot(xm[1:], 20 * np.log10(np.maximum(celt_nb_i[1:], 1e-6) / celt_nb_i[1]),
        color="#C0504D", lw=1.3, ls="--", label="CELT 相对首列 dB")
ax.set_xlabel("沿断面距离 (km)"); ax.set_ylabel("相对振幅 (dB)")
ax.set_title("C  沿程相对振幅（dB）", loc="left", fontweight="bold")
ax.legend(fontsize=8); ax.grid(alpha=0.25)

ax = fig.add_subplot(2, 2, 4)
ax.plot(xm, amp_eta * 100, color="#4F8A5B", lw=1.8)
ax.set_xlabel("沿断面距离 (km)"); ax.set_ylabel("M2 水位振幅 (cm)")
ax.set_title("D  沿断面 M2 水位振幅（应远小于 99 cm 的开边界值，说明有驻波成分）",
             loc="left", fontweight="bold", fontsize=9)
ax.grid(alpha=0.25)

fig.suptitle("TJ-A1 断面 2DV：带 u_bc 的 Flather 算例（%d 帧，%.2f–%.2f 天）"
             % (len(fr), t_all[0] / 86400, t_all[-1] / 86400),
             fontsize=12, fontweight="bold", x=0.01, ha="left")
fig.tight_layout(rect=[0, 0, 1, 0.95])
p = os.path.join(OUT, "断面衰减_M2.png")
fig.savefig(p, dpi=200, bbox_inches="tight")
print("已保存:", p)
