# -*- coding: utf-8 -*-
"""85_make_2dv_r06_geo.py —— 用真实 R06 断面经纬度重建 2DV 算例（修正水平压缩）

背景：81_make_2dv_r06.py 把 543 km 的深度剖面铺在了 250 km 的经纬度跨度上，
底部坡度被整体放大 2.17 倍（γ 随之失真）。本脚本改用 data/R/R06_comma.txt
的真实经纬度（115.09°E/22.09°N → 120.13°E/20.74°N，543.31 km），
251 列等距抽样，列距 2.173 km，与 CELT 断面一致。

用法：
  python 85_make_2dv_r06_geo.py <名字> <M2|K1> <模板算例 r06|r06z> <深端振幅> <浅端振幅> <天数>
"""
import os, sys, shutil, numpy as np, netCDF4 as nc

NAME, CONST, TMPL = sys.argv[1], sys.argv[2].upper(), sys.argv[3]
ADEEP, ASH, DAYS = float(sys.argv[4]), float(sys.argv[5]), float(sys.argv[6])

HERE = os.path.dirname(os.path.abspath(__file__)); PROJ = os.path.dirname(HERE)
SRC = os.path.join(PROJ, TMPL); OUT = os.path.join(PROJ, NAME)
SEC = os.path.join(os.path.dirname(PROJ), "data", "R", "R06_comma.txt")
G = 9.81
OM = {"M2": 1.405189028e-4, "K1": 7.2921e-5}[CONST]
NX = 251

# ---------- 真实断面经纬度 ----------
d = np.loadtxt(SEC, delimiter=",")
lon0, lat0, h0 = d[:, 0], d[:, 1], -d[:, 2]
idx = np.round(np.linspace(0, len(lon0) - 1, NX)).astype(int)
lon, lat, H = lon0[idx], lat0[idx], h0[idx]

R = 6371.0
dlon = np.diff(lon) * np.cos(np.radians(0.5 * (lat[1:] + lat[:-1]))) * np.pi / 180 * R
dlat = np.diff(lat) * np.pi / 180 * R
seg = np.hypot(dlon, dlat)

# ---------- 模板里的拓扑 ----------
L = open(os.path.join(SRC, "hgrid.gr3")).read().split("\n")
ne, nn = map(int, L[1].split()); body = L[2 + nn:]
assert nn == 2 * NX, (nn, NX)

os.makedirs(OUT, exist_ok=True)
nodes = []
for row in range(2):
    dlat_off = 0.02 * row
    for i in range(NX):
        nodes.append("%d %.6f %.6f %.3f" % (row * NX + i + 1, lon[i], lat[i] + dlat_off, H[i]))
header = "2DV R06 real geometry (543.3 km, 2.173 km/col, H 94-3823 m)"
for fn in ["hgrid.gr3", "hgrid.ll"]:
    open(os.path.join(OUT, fn), "w").write("\n".join([header, L[1]] + nodes + body))

# ---------- 常值 drag / diffusivity（坐标用米） ----------
for fn, val in [("drag.gr3", "0.002500"), ("diffmin.gr3", "0.000001"), ("diffmax.gr3", "0.000001")]:
    rows = []
    for row in range(2):
        for i in range(NX):
            rows.append("%d %.3f %.3f %s" % (row * NX + i + 1, i * 2173.3, row * 2173.3, val))
    open(os.path.join(OUT, fn), "w").write("\n".join(["const " + fn, "%d %d" % (250, 2 * NX)] + rows) + "\n")

for fn in ["vgrid.in", "ts.ic", "tvd.prop", "param.nml"]:
    shutil.copy2(os.path.join(SRC, fn), os.path.join(OUT, fn))

# ---------- 边界 ----------
name = "m2" if CONST == "M2" else "k1"
open(os.path.join(OUT, "bctides.in"), "w").write(
    "1-Jan-2020 00:00:00 ! %g day\n" % DAYS +
    "1 1000. ntip\n%s\n2 %.6f %.9e 0.985983 73.0834\n" % (CONST, ADEEP, OM) +
    "1 nbfr\n%s\n%.9e 0.985983 73.0834\n" % (CONST, OM) +
    "2 nope\n2 3 4 0 0 ! deep end (%.0f m)\n%s\n%.6f 73.0834130\n%.6f 73.0834130\n"
    % (H.max(), name, ADEEP, ADEEP) +
    "2 3 4 0 0 ! shallow end (%.0f m)\n%s\n%.6f 54.5022209\n%.6f 54.5022209\n"
    % (H.min(), name, ASH, ASH))

# ---------- uv3D.th.nc ----------
nvrt = int(open(os.path.join(SRC, "ts.ic")).read().split("\n")[0])
step = 1800.0; nt = int(DAYS * 86400 / step) + 1; t = np.arange(nt) * step
Ud = ADEEP * np.sqrt(G / H.max()); Us = ASH * np.sqrt(G / H.min())
ts = np.zeros((nt, 4, nvrt, 2), np.float32)
for j, U, ph in [(0, Ud, 73.0834), (1, Ud, 73.0834), (2, Us, 54.5022), (3, Us, 54.5022)]:
    ts[:, j, :, 0] = (U * np.cos(OM * t - np.radians(ph)))[:, None]
ds = nc.Dataset(os.path.join(OUT, "uv3D.th.nc"), "w", format="NETCDF4")
ds.createDimension("nComponents", 2); ds.createDimension("nLevels", nvrt)
ds.createDimension("nOpenBndNodes", 4); ds.createDimension("time", nt); ds.createDimension("one", 1)
v = ds.createVariable("time_step", "f4", ("one",)); v[:] = step
v = ds.createVariable("time_series", "f4", ("time", "nOpenBndNodes", "nLevels", "nComponents")); v[:] = ts
v = ds.createVariable("time", "f4", ("time",)); v[:] = (t - t[0]) / 86400.0
ds.close()

p = open(os.path.join(SRC, "param.nml")).read()
for a, b in [("rnday = 8.0", "rnday = %g" % DAYS), ("rnday = 8 !", "rnday = %g !" % DAYS)]:
    p = p.replace(a, b)
open(os.path.join(OUT, "param.nml"), "w").write(p)
os.makedirs(os.path.join(OUT, "outputs"), exist_ok=True)

print("%s: %s, %d 层, 真实几何 %.1f km" % (NAME, CONST, nvrt, seg.sum()))
print("  起点 (%.3f, %.3f) H=%.0f → 终点 (%.3f, %.3f) H=%.0f" % (lon[0], lat[0], H[0], lon[-1], lat[-1], H[-1]))
print("  列距 中位 %.3f km（修正前 1.00 km）" % np.median(seg))
print("  深端 A=%.4f m, 浅端 A=%.4f m, %g 天" % (ADEEP, ASH, DAYS))
