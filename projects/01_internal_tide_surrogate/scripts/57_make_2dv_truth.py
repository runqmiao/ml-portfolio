#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
57_make_2dv_truth.py
生成"动力真值"算例 schism_2dv_truth/：
  - 单一 M2 强迫（放大 1.5 倍，避免多分潮混叠，让 M4 干净可提）
  - DX=1 km（dt 可放到 5 s，CFL 安全），NLEV=40
  - rnday=12 天（留 4–5 天 spin-up）
  - 输出每小时（nspool=720）
用法：~/anaconda3/envs/pyschism/bin/python scripts/57_make_2dv_truth.py
"""
import os, re, numpy as np, netCDF4 as nc

HERE = os.path.dirname(os.path.abspath(__file__)); PROJ = os.path.dirname(HERE)
NPZ = os.path.normpath(os.path.join(PROJ, "..", "验证",
      "section_start116_20p5_pass_TJA1_250km_1024pts_results.npz"))
SRC = os.path.join(PROJ, "schism_2dv")
OUT = os.path.join(PROJ, "schism_2dv_truth"); os.makedirs(OUT, exist_ok=True)

DX, NY, DY, NLEV, DT, RNDAY = 1000.0, 2, 1000.0, 40, 5.0, 12.0
AMP_SCALE = 1.5
M2_AMP, M2_PHA, M2_OM = 0.223778, 73.0834130, 1.405189028e-04

d = np.load(NPZ, allow_pickle=True)
X, H = d["x_out"].astype(float), d["H_profile"].astype(float)
N2, Z = d["N2_interpolated_values"], d["z_out"].astype(float)
COL = 620
nx = int(round(X.max() / DX)) + 1
xs = np.linspace(0, X.max(), nx); Hx = np.interp(xs, X, H); ys = np.arange(NY) * DY
nodes = [(xs[i], ys[j], Hx[i]) for j in range(NY) for i in range(nx)]
nn, ne = len(nodes), (nx - 1) * (NY - 1)
eids = []
for j in range(NY - 1):
    for i in range(nx - 1):
        n1 = j * nx + i + 1; eids.append((n1, n1 + 1, n1 + 1 + nx, n1 + nx))
open_nodes = [j * nx + nx for j in range(NY)]
land = [list(range(1, nx)), list(range(2 * nx - 1, nx, -1))]
LON0, LAT0, LON1, LAT1 = 116.0, 20.5, 118.267, 19.769
lonlat = []
for (x, y, h) in nodes:
    t = x / X.max()
    lonlat.append((LON0 + t * (LON1 - LON0), LAT0 + t * (LAT1 - LAT0) + (y / 1000.0) * 1e-4, h))

def write_grid(fn):
    with open(os.path.join(OUT, fn), "w") as f:
        f.write("2DV SCS slope section (TJ-A1) lon/lat\n%d %d\n" % (ne, nn))
        for i, (lo, la, h) in enumerate(lonlat, 1): f.write("%d %.6f %.6f %.3f\n" % (i, lo, la, h))
        for i, nd in enumerate(eids, 1): f.write("%d 4 %d %d %d %d\n" % (i, *nd))
        f.write("1 !nope\n%d !neta\n%d\n" % (len(open_nodes), len(open_nodes)))
        for i in open_nodes: f.write("%d\n" % i)
        f.write("%d !nland\n%d !nvel\n" % (len(land), sum(len(s) for s in land)))
        for s in land:
            f.write("%d\n" % len(s))
            for i in s: f.write("%d\n" % i)
write_grid("hgrid.gr3"); write_grid("hgrid.ll")

with open(os.path.join(OUT, "vgrid.in"), "w") as f:
    f.write("2\n%d 1 1.e6\nZ levels\n1  -1.e6\nS levels\n30. 0.7 5.\n" % NLEV)
    for k in range(1, NLEV + 1): f.write("%d %.6f\n" % (k, -1.0 + k / NLEV))

n2c = np.clip(np.nan_to_num(N2[:, COL].astype(float), nan=1e-6), 1e-6, 2e-4)
dz = np.abs(np.gradient(Z)); dT = -n2c / (9.81 * 1.5e-4)
Tr = np.cumsum(dT * dz); T = 24.0 + (Tr - Tr[0]) * ((6.0 - 24.0) / (Tr[-1] - Tr[0]))
S = np.linspace(34.9, 34.5, len(Z))
sig = np.linspace(-Z.max(), 0.0, NLEV)
with open(os.path.join(OUT, "ts.ic"), "w") as f:
    f.write("%d\n" % NLEV)
    for k in range(NLEV):
        f.write("%d %.6f %.4f %.4f\n" % (k + 1, sig[k], np.interp(-sig[k], Z, T), np.interp(-sig[k], Z, S)))

Cd = 2.5e-3
for fn, val in [("drag.gr3", Cd), ("diffmin.gr3", 1e-6), ("diffmax.gr3", 1e-2)]:
    with open(os.path.join(OUT, fn), "w") as f:
        f.write("const %s\n%d %d\n" % (fn, ne, nn))
        for i, (x, y, h) in enumerate(nodes, 1): f.write("%d %.3f %.3f %.6f\n" % (i, x, y, val))
with open(os.path.join(OUT, "tvd.prop"), "w") as f:
    for i in range(1, ne + 1): f.write("%d 1\n" % i)

# bctides：只留 M2，振幅放大 1.5
A = M2_AMP * AMP_SCALE
with open(os.path.join(OUT, "bctides.in"), "w") as f:
    f.write("1-Jan-2020 00:00:00 ! 12 day\n1 1000. ntip\nM2\n2 %.6f  %.9e 0.985983 %.4f\n" % (A, M2_OM, M2_PHA))
    f.write("1 nbfr\nM2\n%.9e 0.985983 %.4f\n" % (M2_OM, M2_PHA))
    f.write("1 nope\n%d 3 4 0 0 ! harmonic elev + radiation\n" % NY)
    f.write("m2\n")
    for _ in range(NY): f.write("%.6f %.7f\n" % (A, M2_PHA))

# uv3D.th.nc：u_bc = sqrt(g/H_bc) * eta(t)，M2 单分潮
H_bc = float(max(H[0], H[-1]))
NT = int(np.ceil(RNDAY * 86400 / 3600.0)) + 3
tt = np.arange(NT) * 3600.0
eta = A * np.cos(M2_OM * tt[:, None] - np.deg2rad(M2_PHA)) + np.zeros((tt.size, NY))
u = np.sqrt(9.81 / H_bc) * eta
ds = nc.Dataset(os.path.join(OUT, "uv3D.th.nc"), "w", format="NETCDF3_64BIT_OFFSET")
ds.createDimension("nComponents", 2); ds.createDimension("nLevels", NLEV)
ds.createDimension("nOpenBndNodes", NY); ds.createDimension("time", NT)
v = ds.createVariable("time_step", "f4"); v.assignValue(np.float32(3600.0))
v = ds.createVariable("time_series", "f4", ("time", "nOpenBndNodes", "nLevels", "nComponents"))
v[:, :, :, 0] = np.repeat(u[:, :, None], NLEV, axis=2); v[:, :, :, 1] = 0.0; v.units = "m/s"
ds.createVariable("time", "f4", ("time",))[:] = tt.astype(np.float32); ds.close()

txt = open(os.path.join(SRC, "param.nml"), encoding="utf-8", errors="ignore").read()
def setp(txt, k, v):
    return re.sub(r"^(\s*%s\s*=\s*)([^\s!]+)" % re.escape(k), lambda m: m.group(1) + v, txt, count=1, flags=re.M)
for k, v in [("rnday", "%.1f" % RNDAY), ("dt", "%.1f" % DT), ("nspool", "720"), ("ihfskip", "720"), ("dramp", "2.")]:
    txt = setp(txt, k, v)
open(os.path.join(OUT, "param.nml"), "w").write(txt)
print("done: ne=%d nn=%d NLEV=%d dt=%.1f rnday=%.1f M2=%.3f m u_bc=%.4f m/s"
      % (ne, nn, NLEV, DT, RNDAY, A, np.abs(u).max()))
