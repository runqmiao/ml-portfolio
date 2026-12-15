# -*- coding: utf-8 -*-
"""81_make_2dv_r06.py —— 把 R06 真实断面（543 km、94–3823 m）搬进 SCHISM 2DV。

沿用 openbc3 的网格拓扑（251 列 × 2 行、40 个 sigma 层），把节点水深换成
R06 断面按 543/250 km 等距重采样的 251 个深度；层结由 R06 的 N² 沿断面
积分成 T(z)（S 取常数 34.8）。深端开边界（M2，A=0.3357 m，相位 73.08°），
浅端为陆地（R06 断面止于 94 m）。
"""
import os, shutil, numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); PROJ = os.path.dirname(HERE)
SRC = os.path.join(PROJ, "schism_2dv_openbc3")
OUT = os.path.join(PROJ, "schism_2dv_r06")
OM = 1.405189028e-4
G, RHO0, ALPHA = 9.81, 1027.0, 0.2
NX = 251
A0, PHA0 = 0.335667, 73.0834130

d = np.load(os.path.join(PROJ, "data", "real", "R06_results.npz"), allow_pickle=True)
XS, HS = d["X_km"], d["H_profile"]
N2S, ZS = d["N2_interpolated_values"], d["new_depth"]

x_new = np.linspace(XS[0], XS[-1], NX)          # 251 列等距
H = np.interp(x_new, XS, HS)
N2 = np.empty((NX, ZS.size))
for i in range(NX):
    N2[i] = np.interp(x_new[i], XS, N2S[0]) if False else np.array(
        [np.interp(x_new[i], XS, N2S[k]) for k in range(ZS.size)])

os.makedirs(OUT, exist_ok=True)
for fn in ["vgrid.in", "drag.gr3", "diffmin.gr3", "diffmax.gr3", "param.nml"]:
    shutil.copy2(os.path.join(SRC, fn), os.path.join(OUT, fn))

# ---- 网格 ----
L = open(os.path.join(SRC, "hgrid.gr3")).read().split("\n")
H0 = L[1]
ne, nn = map(int, H0.split())
assert nn == 502 and ne == 250, (ne, nn)
lines_nodes = L[2:2 + nn]
body = L[2 + nn:]
new_nodes = []
for i in range(nn):
    tok = lines_nodes[i].split()
    col = i % NX
    new_nodes.append("%s %s %s %.3f" % (tok[0], tok[1], tok[2], H[col]))
open(os.path.join(OUT, "hgrid.gr3"), "w").write(
    "\n".join(["2DV R06 real section (543 km, 94-3823 m)", H0] + new_nodes + body))
L2 = open(os.path.join(SRC, "hgrid.ll")).read().split("\n")
ln = L2[2:2 + nn]
nn2 = []
for i in range(nn):
    tok = ln[i].split()
    lon = 116.0 + 2.27 * (i % NX) / (NX - 1)
    lat = 20.50 + (0.02 if i >= NX else 0.0)
    nn2.append("%s %.6f %.6f %.3f" % (tok[0], lon, lat, H[i % NX]))
open(os.path.join(OUT, "hgrid.ll"), "w").write(
    "\n".join(["2DV R06 real section", L2[1]] + nn2 + L2[2 + nn:]))

# ---- 层结：由 N² 积分成 T(z)，S 固定 ----
nvrt = 40
sig = np.linspace(-1.0, 0.0, nvrt)
# SCHISM 该版本 ts.ic 只读“单条平均剖面”，用最深一列的 N² 积分成 T(z)
Hd = float(H.max())
z = sig * Hd
zz = np.minimum(-z, ZS[-1])
N2col = np.array([np.interp(x_new[-1], XS, N2S[k]) for k in range(ZS.size)])
n2 = np.array([np.interp(zz[k], ZS, N2col) for k in range(nvrt)])
n2 = np.maximum(n2, 1e-9)
dTdz = n2 * RHO0 / (G * ALPHA)
T = np.zeros(nvrt)
for k in range(nvrt - 2, -1, -1):
    T[k] = T[k + 1] - dTdz[k] * abs(z[k + 1] - z[k])   # 温度向上递增
T = 2.0 + (T - T.min())
T = np.minimum(T, 29.0)
with open(os.path.join(OUT, "ts.ic"), "w") as f:
    f.write("%d\n" % nvrt)
    for k in range(nvrt):
        f.write("%d %.6f %.5f %.4f\n" % (k + 1, z[k], T[k], 34.8))
print("T 范围 %.1f–%.1f ℃" % (T.min(), T.max()))

# ---- 边界：深端开、浅端陆 ----
open(os.path.join(OUT, "bctides.in"), "w").write(
    "1-Jan-2020 00:00:00 ! 8 day\n"
    "1 1000. ntip\nM2\n"
    "2 0.335667 1.405189028e-04 0.985983 73.0834\n"
    "1 nbfr\nM2\n1.405189028e-04 0.985983 73.0834\n"
    "2 nope\n"
    "2 3 1 0 0 ! deep end: incident M2 + Flather\n"
    "m2\n0.335667 73.0834130\n0.335667 73.0834130\n"
    "2 3 1 0 0 ! shallow end: transmitted M2 (94 m, A ~ H^-1/4)\n"
    "m2\n0.780000 54.5022209\n0.780000 54.5022209\n")

# ---- param.nml: 8 天、dt 5 s ----
p = open(os.path.join(OUT, "param.nml")).read()
p = p.replace("rnday = 4.0", "rnday = 8.0")
p = p.replace("nspool = 720", "nspool = 864")     # 每 1.2 h 输出
p = p.replace("ihfskip = 720", "ihfskip = 864")
open(os.path.join(OUT, "param.nml"), "w").write(p)
print("built", OUT, "H: %.0f–%.0f m，x 间距 %.2f km" % (H.min(), H.max(), x_new[1] - x_new[0]))
