# -*- coding: utf-8 -*-
"""99_make_2dv_from_section.py —— 用任意真实断面（data/R/*.txt）生成 2DV 算例。

相对 85 的变化：断面文件、名字、潮族、天数都从命令行给，振幅按 H^(-1/4) 统一外推，
保证不同断面拿到的是同一套"等效强迫"。

用法：
  99_make_2dv_from_section.py <算例名> <断面文件> <M2|K1> <模板算例> [天数]
例：
  99_make_2dv_from_section.py schism_2dv_nw8 data/R/R_NW8_comma.txt M2 schism_2dv_r06z 8
"""
import os, sys, shutil, numpy as np, netCDF4 as nc

NAME, SECARG = sys.argv[1], sys.argv[2]
CONST = sys.argv[3].upper()
TMPL = sys.argv[4]
DAYS = float(sys.argv[5]) if len(sys.argv) > 5 else 8.0

HERE = os.path.dirname(os.path.abspath(__file__)); PROJ = os.path.dirname(HERE)
SRC = os.path.join(PROJ, TMPL); OUT = os.path.join(PROJ, NAME)
SEC = SECARG if os.path.isabs(SECARG) else os.path.join(os.path.dirname(PROJ), SECARG)
G = 9.81
OM = {"M2": 1.405189028e-4, "K1": 7.2921e-5}[CONST]
NX = 251
# 参考强迫：R06 深端 3823 m 对应 0.3357 m，按 H^-1/4 外推到其他深度
A_REF, H_REF = 0.3357, 3823.0

# 断面文件有两种写法：逗号分隔（*_comma.txt）与空格分隔（如 R01.txt），自动判别
try:
    d = np.loadtxt(SEC, delimiter=",")
    if d.ndim != 2 or d.shape[1] < 3:
        raise ValueError
except ValueError:
    d = np.loadtxt(SEC)
lon0, lat0, h0 = d[:, 0], d[:, 1], -d[:, 2]
idx = np.round(np.linspace(0, len(lon0) - 1, NX)).astype(int)
lon, lat, H = lon0[idx], lat0[idx], h0[idx]

R = 6371.0
dlon = np.diff(lon) * np.cos(np.radians(0.5 * (lat[1:] + lat[:-1]))) * np.pi / 180 * R
dlat = np.diff(lat) * np.pi / 180 * R
seg = np.hypot(dlon, dlat)
Ltot = seg.sum()

L = open(os.path.join(SRC, "hgrid.gr3")).read().split("\n")
ne, nn = map(int, L[1].split()); body = L[2 + nn:]
assert nn == 2 * NX, (nn, NX)

os.makedirs(OUT, exist_ok=True)
nodes = []
for row in range(2):
    for i in range(NX):
        nodes.append("%d %.6f %.6f %.3f" % (row * NX + i + 1, lon[i], lat[i] + 0.02 * row, H[i]))
header = "2DV from %s (%.1f km, H %.0f-%.0f m)" % (os.path.basename(SEC), Ltot, H.min(), H.max())
for fn in ["hgrid.gr3", "hgrid.ll"]:
    open(os.path.join(OUT, fn), "w").write("\n".join([header, L[1]] + nodes + body))

dx = Ltot * 1000.0 / (NX - 1)
for fn, val in [("drag.gr3", "0.002500"), ("diffmin.gr3", "0.000001"), ("diffmax.gr3", "0.000001")]:
    rows = ["%d %.3f %.3f %s" % (row * NX + i + 1, i * dx, row * dx, val)
            for row in range(2) for i in range(NX)]
    open(os.path.join(OUT, fn), "w").write("\n".join(["const " + fn, "%d %d" % (ne, 2 * NX)] + rows) + "\n")

for fn in ["vgrid.in", "tvd.prop"]:
    shutil.copy2(os.path.join(SRC, fn), os.path.join(OUT, fn))

A_DEEP = A_REF * (H_REF / H.max()) ** 0.25
A_SH = A_REF * (H_REF / H.min()) ** 0.25
PH_D, PH_S = 73.0834, 54.5022
name = "m2" if CONST == "M2" else "k1"
open(os.path.join(OUT, "bctides.in"), "w").write(
    "1-Jan-2020 00:00:00 ! %g day\n" % DAYS +
    "1 1000. ntip\n%s\n2 %.6f %.9e 0.985983 %.4f\n" % (CONST, A_DEEP, OM, PH_D) +
    "1 nbfr\n%s\n%.9e 0.985983 %.4f\n" % (CONST, OM, PH_D) +
    "2 nope\n2 3 4 0 0 ! deep end (%.0f m)\n%s\n%.6f %.7f\n%.6f %.7f\n"
    % (H.max(), name, A_DEEP, PH_D, A_DEEP, PH_D) +
    "2 3 4 0 0 ! shallow end (%.0f m)\n%s\n%.6f %.7f\n%.6f %.7f\n"
    % (H.min(), name, A_SH, PH_S, A_SH, PH_S))

nvrt = int(open(os.path.join(SRC, "ts.ic")).read().split("\n")[0])
# ts.ic 是单剖面初始场，其深度必须 >= 断面最大水深（否则 ABORT: node depth too big）
tic = open(os.path.join(SRC, "ts.ic")).read().split("\n")
f = tic[1].split()
if abs(float(f[1])) < H.max():
    f[1] = "-%.3f" % H.max()
    tic[1] = " ".join(f)
open(os.path.join(OUT, "ts.ic"), "w").write("\n".join(tic))
step = 1800.0; nt = int(DAYS * 86400 / step) + 1; t = np.arange(nt) * step
Ud = A_DEEP * np.sqrt(G / H.max()); Us = A_SH * np.sqrt(G / H.min())
ts = np.zeros((nt, 4, nvrt, 2), np.float32)
for j, U, ph in [(0, Ud, PH_D), (1, Ud, PH_D), (2, Us, PH_S), (3, Us, PH_S)]:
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

print("%s: %s  断面 %s" % (NAME, CONST, os.path.basename(SEC)))
print("  长 %.1f km，列距中位 %.3f km，H %.0f-%.0f m（%d 层）"
      % (Ltot, np.median(seg), H.min(), H.max(), nvrt))
print("  深端 A=%.3f m，浅端 A=%.3f m，%g 天" % (A_DEEP, A_SH, DAYS))
