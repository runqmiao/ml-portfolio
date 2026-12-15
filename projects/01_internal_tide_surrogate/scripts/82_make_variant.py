# -*- coding: utf-8 -*-
"""82_make_variant.py —— 由 R06 断面派生变体算例（改潮种 / 改坡度）。

用法：python 82_make_variant.py <名字> <const: M2|K1> <坡度缩放> <天数>
"""
import os, sys, shutil, numpy as np, netCDF4 as nc

NAME = sys.argv[1]; CONST = sys.argv[2].upper()
FAC = float(sys.argv[3]); DAYS = float(sys.argv[4])
HERE = os.path.dirname(os.path.abspath(__file__)); PROJ = os.path.dirname(HERE)
SRC = os.path.join(PROJ, "schism_2dv_r06"); OUT = os.path.join(PROJ, NAME)
G = 9.81
OM = {"M2": 1.405189028e-4, "K1": 7.2921e-5}[CONST]
ADEEP = {"M2": 0.335667, "K1": 0.10}[CONST]
if len(sys.argv) > 5: ADEEP = float(sys.argv[5])   # 可覆盖深端振幅（K1 同振幅对照用）
ASH_OVR = float(sys.argv[6]) if len(sys.argv) > 6 else None

d = np.load(os.path.join(PROJ, "data", "real", "R06_results.npz"), allow_pickle=True)
XS, HS = d["X_km"], d["H_profile"]
N2S, ZS = d["N2_interpolated_values"], d["new_depth"]
NX = 251
x_new = np.linspace(XS[0], XS[-1], NX)
H0 = np.interp(x_new, XS, HS)
H = np.maximum(H0, 30.0)   # 地形不动；FAC 改为层结强度因子（扫 γ）

os.makedirs(OUT, exist_ok=True)
for fn in ["vgrid.in", "drag.gr3", "diffmin.gr3", "diffmax.gr3", "tvd.prop", "hgrid.ll"]:
    shutil.copy2(os.path.join(SRC, fn), os.path.join(OUT, fn))

L = open(os.path.join(SRC, "hgrid.gr3")).read().split("\n")
ne, nn = map(int, L[1].split()); nodes = L[2:2+nn]; body = L[2+nn:]
new_nodes = []
for i in range(nn):
    tok = nodes[i].split(); col = i % NX
    new_nodes.append("%s %s %s %.3f" % (tok[0], tok[1], tok[2], H[col]))
open(os.path.join(OUT, "hgrid.gr3"), "w").write("\n".join([NAME, L[1]] + new_nodes + body))

# 层结：沿用 R06 深端平均剖面，按新深度重采样
Lt = open(os.path.join(SRC, "ts.ic")).read().split("\n")
nvrt = int(Lt[0]); base = np.array([[float(v) for v in Lt[1+k].split()[1:]] for k in range(nvrt)])
z0, T0, S0 = base[:, 0], base[:, 1], base[:, 2]
with open(os.path.join(OUT, "ts.ic"), "w") as f:
    f.write("%d\n" % nvrt)
    for k in range(nvrt):
        z = z0[k] * H.max() / abs(z0[0])
        T = T0[0] + (np.interp(z, z0, T0) - T0[0]) * FAC
        if T.max() > 29.0:
            T = T0[0] + (T - T0[0]) * (27.0 / (T.max() - T0[0]))
        f.write("%d %.6f %.5f %.4f\n" % (k+1, z, T, 34.8))

# 边界
name = "m2" if CONST == "M2" else "k1"
Ash = ASH_OVR if ASH_OVR is not None else ADEEP * (3820.4 / H.min()) ** 0.25
open(os.path.join(OUT, "bctides.in"), "w").write(
    "1-Jan-2020 00:00:00 ! %g day\n" % DAYS +
    "1 1000. ntip\n%s\n2 %.6f %.9e 0.985983 73.0834\n" % (CONST, ADEEP, OM) +
    "1 nbfr\n%s\n%.9e 0.985983 73.0834\n" % (CONST, OM) +
    "2 nope\n2 3 4 0 0 ! deep\n%s\n%.6f 73.0834130\n%.6f 73.0834130\n" % (name, ADEEP, ADEEP) +
    "2 3 4 0 0 ! shallow\n%s\n%.6f 54.5022209\n%.6f 54.5022209\n" % (name, Ash, Ash))

# uv3D
step = 1800.0; nt = int(DAYS*86400/step)+1; t = np.arange(nt)*step
Ud = ADEEP*np.sqrt(G/H.max()); Us = Ash*np.sqrt(G/H.min())
ts = np.zeros((nt, 4, nvrt, 2), np.float32)
for j, U, ph in [(0, Ud, 73.0834), (1, Ud, 73.0834), (2, Us, 54.5022), (3, Us, 54.5022)]:
    ts[:, j, :, 0] = (U*np.cos(OM*t-np.radians(ph)))[:, None]
ds = nc.Dataset(os.path.join(OUT, "uv3D.th.nc"), "w", format="NETCDF4")
ds.createDimension("nComponents",2); ds.createDimension("nLevels",nvrt)
ds.createDimension("nOpenBndNodes",4); ds.createDimension("time",nt); ds.createDimension("one",1)
v=ds.createVariable("time_step","f4",("one",)); v[:]=step
v=ds.createVariable("time_series","f4",("time","nOpenBndNodes","nLevels","nComponents")); v[:]=ts
v=ds.createVariable("time","f4",("time",)); v[:]=(t-t[0])/86400.0
ds.close()

p = open(os.path.join(SRC, "param.nml")).read().replace("rnday = 8.0", "rnday = %g" % DAYS)
p = p.replace("nspool = 864", "nspool = 864").replace("ihfskip = 864", "ihfskip = 864")
open(os.path.join(OUT, "param.nml"), "w").write(p)
os.makedirs(os.path.join(OUT, "outputs"), exist_ok=True)
print("%s: %s, 坡度×%.1f, H %.0f–%.0f m，浅端 A=%.3f m，%g 天" % (NAME, CONST, FAC, H.min(), H.max(), Ash, DAYS))
