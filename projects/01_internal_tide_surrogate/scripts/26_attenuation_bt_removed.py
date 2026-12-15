#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
26_attenuation_bt_removed.py
在 22 的基础上做两件事：(1) 只用后 5 天（避开自旋）；(2) 先减深度平均流速，分离正压/斜压。
输出 synthetic/physics/attenuation_tja1_bt.json + 断面衰减_M2_斜压.png
"""
import os, glob, re, json, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from netCDF4 import Dataset

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CASE = os.path.join(ROOT, "schism_2dv"); OUT = os.path.join(ROOT, "synthetic", "physics")
NPZ = os.path.normpath(os.path.join(ROOT, "..", "验证", "section_start116_20p5_pass_TJA1_250km_1024pts_results.npz"))
OM = 1.405189028e-04; LV_NB, LV_SF = 5, -1
T_START = 5.0 * 86400.0        # 只取 5 天以后

fs = sorted(glob.glob(os.path.join(CASE, "outputs", "schout_*.nc")),
            key=lambda p: int(re.findall(r"_(\d+)\.nc", p)[0]))
t_all, U, E = [], [], []
for f in fs:
    d = Dataset(f)
    tr = np.ravel(d["time"][:])
    if tr.size == 0:
        d.close(); continue
    t = float(tr[0])
    if t < T_START:
        d.close(); continue
    hv = np.array(d["hvel"][:]).squeeze()          # (nNodes, nlev, 2)
    el = np.array(d["elev"][:]).squeeze()
    d.close()
    nx = hv.shape[0] // 2
    t_all.append(t); U.append(hv[:nx, :, 0]); E.append(el[:nx])
t_all = np.array(t_all); U = np.array(U); E = np.array(E)          # (nt, nx, nlev)
ubt = U.mean(axis=2, keepdims=True)                                # 深度平均≈正压
ubc = U - ubt
print("帧 %d，时间 %.2f–%.2f 天，列 %d，层 %d" % (len(t_all), t_all[0]/86400, t_all[-1]/86400, U.shape[1], U.shape[2]))

def harm(sig):
    A = np.column_stack([np.cos(OM * t_all), np.sin(OM * t_all)])
    c, *_ = np.linalg.lstsq(A, sig, rcond=None)
    return np.sqrt(c[0]**2 + c[1]**2), np.degrees(np.arctan2(-c[1], c[0]))

amp_nb_bt, _ = harm(ubt[:, 0, 0])          # 正压近底
amp_nb_bc, ph_nb_bc = harm(ubc[:, :, LV_NB])
amp_sf_bc, _ = harm(ubc[:, :, LV_SF])
amp_eta, ph_eta = harm(E)

d = np.load(NPZ); Hp = d["H_profile"].astype(float); Xkm = d["X_km"].astype(float)
u = d["u"]; z = d["z_out"]; nx = amp_nb_bc.shape[0]
def celt_at(sig):
    out = np.full(u.shape[0], np.nan + 0j)
    for i in range(u.shape[0]):
        m = np.isfinite(u[i]) & (z <= Hp[i]); s = z[m] / Hp[i]
        out[i] = (np.interp(sig, s, u[i, m].real, left=np.nan, right=np.nan) +
                  1j*np.interp(sig, s, u[i, m].imag, left=np.nan, right=np.nan))
    return out
DX = Xkm[-1]/(nx-1); xm = np.arange(nx)*DX
c_nb = np.interp(xm, Xkm, np.abs(celt_at(1.0-(LV_NB+0.5)/50.0)))
c_sf = np.interp(xm, Xkm, np.abs(celt_at(0.01)))

res = dict(n_frames=int(len(t_all)), t_from=float(t_all[0]/86400), t_to=float(t_all[-1]/86400))
res["near_bottom_barotropic_amp"] = float(np.median(amp_nb_bt))
res["near_bottom_baroclinic"] = dict(peak_km=float(xm[np.argmax(amp_nb_bc)]), peak_amp=float(amp_nb_bc.max()),
                                     amp_mean=float(amp_nb_bc.mean()), amp_last100_median=float(np.median(amp_nb_bc[-200:])),
                                     celt_peak_amp=float(c_nb.max()), ratio_model_to_celt=float(amp_nb_bc.max()/c_nb.max()))
res["surface_baroclinic"] = dict(peak_km=float(xm[np.argmax(amp_sf_bc)]), peak_amp=float(amp_sf_bc.max()),
                                 celt_peak_amp=float(c_sf.max()), ratio=float(amp_sf_bc.max()/c_sf.max()))
res["eta"] = dict(amp_min=float(amp_eta.min()), amp_max=float(amp_eta.max()), amp_mean=float(amp_eta.mean()))
json.dump(res, open(os.path.join(OUT, "attenuation_tja1_bt.json"), "w"), ensure_ascii=False, indent=2)
print(json.dumps(res, ensure_ascii=False, indent=2))

plt.rcParams.update({"font.size": 9, "axes.linewidth": 0.8,
                     "font.sans-serif": ["Heiti SC", "Songti SC", "DejaVu Sans"], "axes.unicode_minus": False})
fig = plt.figure(figsize=(13, 9))
ax = fig.add_subplot(2, 2, 1)
ax.plot(xm, amp_nb_bc*100, color="#2E6DA4", lw=1.8, label="SCHISM 斜压 M2（近底）")
ax.plot(xm, c_nb*100, color="#C0504D", lw=1.4, ls="--", label="CELT 线性（同层）")
ax.axhline(amp_nb_bt*100, color="0.4", lw=1.0, ls=":", label="正压 M2（深度平均）")
ax.set_xlabel("沿断面距离 (km)"); ax.set_ylabel("流速振幅 (cm/s)")
ax.set_title("A  近底 M2：斜压分量 vs CELT", loc="left", fontweight="bold"); ax.legend(fontsize=8); ax.grid(alpha=.25)
ax = fig.add_subplot(2, 2, 2)
ax.plot(xm, amp_sf_bc*100, color="#2E6DA4", lw=1.8, label="SCHISM 斜压 M2（表层）")
ax.plot(xm, c_sf*100, color="#C0504D", lw=1.4, ls="--", label="CELT 线性（表层）")
ax.set_xlabel("沿断面距离 (km)"); ax.set_ylabel("流速振幅 (cm/s)")
ax.set_title("B  表层 M2 斜压分量", loc="left", fontweight="bold"); ax.legend(fontsize=8); ax.grid(alpha=.25)
ax = fig.add_subplot(2, 2, 3)
ax.plot(t_all/86400, ubt[:, 0, 0]*100, color="0.4", lw=1.0)
ax.plot(t_all/86400, U[:, 0, LV_NB]*100, color="#2E6DA4", lw=1.0, alpha=.7, label="深端近底总 u")
ax.set_xlabel("时间 (天)"); ax.set_ylabel("u (cm/s)")
ax.set_title("C  深端时间序列（后 5 天）", loc="left", fontweight="bold"); ax.legend(fontsize=8); ax.grid(alpha=.25)
ax = fig.add_subplot(2, 2, 4)
ax.plot(xm, ph_nb_bc, color="#2E6DA4", lw=1.6)
ax2 = ax.twinx(); ax2.plot(xm, amp_eta*100, color="#4F8A5B", lw=1.4, alpha=.9); ax2.set_ylabel("M2 水位振幅 (cm)", color="#4F8A5B")
ax.set_xlabel("沿断面距离 (km)"); ax.set_ylabel("近底斜压 M2 相位 (°)")
ax.set_title("D  相位沿程（判断是否行波）", loc="left", fontweight="bold"); ax.grid(alpha=.25)
fig.suptitle("TJ-A1 断面 2DV：减正压后 M2 衰减（10 天算例，仅用后 5 天）", fontsize=12, fontweight="bold", x=.01, ha="left")
fig.tight_layout(rect=[0, 0, 1, .95])
p = os.path.join(OUT, "断面衰减_M2_斜压.png"); fig.savefig(p, dpi=200, bbox_inches="tight"); print("已保存:", p)
