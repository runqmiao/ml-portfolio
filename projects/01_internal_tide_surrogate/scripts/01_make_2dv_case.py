#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
生成 SCHISM 2DV 内潮算例（沿 TJ-A1 断面）
输出目录：celt-residual-nn/schism_2dv/
  hgrid.gr3   : 2DV 窄条网格（x 沿断面 500 m，y 4 单元共 3 km）
  vgrid.in    : 50 层 S 坐标
  ts.ic       : 初始层结（由 npz 的 N2 反演 T 剖面）
  bctides.in  : 外海端开边界 M2/S2/K1/O1（振幅取自真实算例）
  param.nml   : ibtp=1 / dt=60 / rnday=15
用法：/Users/miaorunqiao/anaconda3/envs/celt_env/bin/python scripts/01_make_2dv_case.py
"""
import os, re
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(HERE)
NPZ = os.path.join(PROJ, "..", "验证",
                   "section_start116_20p5_pass_TJA1_250km_1024pts_results.npz")
NPZ = os.path.normpath(NPZ)
TPL_BCT = "/Users/miaorunqiao/mrq/mrqq/SCHISM/新建文件夹/21tide/bctides.in"
TPL_NML = "/Users/miaorunqiao/mrq/mrqq/SCHISM/schism-master/sample_inputs/param.nml"
OUT = os.path.join(PROJ, "schism_2dv")
os.makedirs(OUT, exist_ok=True)

DX = 500.0      # 沿断面间距 m
NY = 2          # 横向节点数（2DV 只有 1 层单元）
DY = 1000.0     # 横向间距 m
NLEV = 50       # 垂向层数
COL_TJA1 = 620  # TJ-A1 所在列（0-based，对应文件里第 621 列）

# ---------- 1. 读地形与层结 ----------
d = np.load(NPZ, allow_pickle=True)
X = d["x_out"].astype(float)          # 0 -> 250200 m
H = d["H_profile"].astype(float)      # 554.7 -> 3149 m
N2 = d["N2_interpolated_values"]      # (800, 1024)
Z = d["z_out"].astype(float)          # 800 层深度坐标

print("地形: %.0f-%.0f m，断面 %.1f km" % (H.min(), H.max(), X.max() / 1e3))
print("N2 @TJ-A1: max %.3e s-2" % np.nanmax(N2[:, COL_TJA1]))

# ---------- 2. 2DV 网格 ----------
nx = int(round(X.max() / DX)) + 1
xs = np.linspace(0, X.max(), nx)
Hx = np.interp(xs, X, H)               # 沿断面水深
ys = np.arange(NY) * DY

nodes = []   # (x, y, depth)
for j in range(NY):
    for i in range(nx):
        nodes.append((xs[i], ys[j], Hx[i]))

nn = len(nodes)
ne = (nx - 1) * (NY - 1)
eids = []      # 单元 (n1,n2,n3,n4)
for j in range(NY - 1):
    for i in range(nx - 1):
        n1 = j * nx + i + 1
        n2 = n1 + 1
        n3 = n2 + nx
        n4 = n1 + nx
        eids.append((n1, n2, n3, n4))

# 开边界：外海端（最后一列，水深最大）
open_nodes = [j * nx + nx for j in range(NY)]
# 陆边界：底边（去掉外海端节点）+ 顶边（倒序，去掉外海端节点）
land_segs = []
if NY >= 2:
    land_segs.append(list(range(1, nx)))                                  # 底边 i=1..nx-1
    land_segs.append(list(range(2 * nx - 1, nx, -1)))                     # 顶边 i=nx-1..1（倒序）
else:
    land_segs.append(list(range(1, nx)))

# ---------- 统一网格输出（ics=2：经纬度 + sigma 垂向） ----------
LON0, LAT0 = 116.0, 20.5      # 断面起点（真实）
LON1, LAT1 = 118.267, 19.769  # 断面终点（真实）
lonlat = []
for (x, y, h) in nodes:
    t = x / X.max()
    lon = LON0 + t * (LON1 - LON0)
    lat = LAT0 + t * (LAT1 - LAT0) + (y / 1000.0) * 1e-4   # 第二行错开约 11 m
    lonlat.append((lon, lat, h))

def write_grid(fname, title):
    # SCHISM 格式：标题 → "ne np" → 节点块 → 单元块(带节点数) → 边界段
    with open(os.path.join(OUT, fname), "w") as f:
        f.write(title + "\n")
        f.write("%d %d\n" % (ne, nn))
        for nid, (lo, la, h) in enumerate(lonlat, start=1):
            f.write("%d %.6f %.6f %.3f\n" % (nid, lo, la, h))
        for eid, nd in enumerate(eids, start=1):
            f.write("%d 4 %d %d %d %d\n" % (eid, nd[0], nd[1], nd[2], nd[3]))
        f.write("1 !nope\n")
        f.write("%d !neta: total # of open boundary nodes\n" % len(open_nodes))
        f.write("%d\n" % len(open_nodes))
        for nid in open_nodes:
            f.write("%d\n" % nid)
        f.write("%d !nland\n" % len(land_segs))
        f.write("%d !nvel\n" % sum(len(s2) for s2 in land_segs))
        for seg in land_segs:
            f.write("%d\n" % len(seg))
            for nid in seg:
                f.write("%d\n" % nid)

write_grid("hgrid.gr3", "2DV SCS slope section (TJ-A1) lon/lat")
write_grid("hgrid.ll", "2DV SCS slope section (TJ-A1) lon/lat")
print("网格: ne=%d np=%d, 开边界 %d 节点, 经纬度 %.3fE-%.3fE / %.3fN-%.3fN"
      % (ne, nn, len(open_nodes), LON0, LON1, LAT1, LAT0))

# 底摩擦文件 drag.gr3（nchi=0 时必读）：Cd 由环境变量 CD 控制（默认 2.5e-3）
Cd = float(os.environ.get("CD", "0.0025"))
with open(os.path.join(OUT, "drag.gr3"), "w") as f:
    f.write("2DV constant drag coefficient Cd=%.4f\n" % Cd)
    f.write("%d %d\n" % (ne, nn))
    for nid, (x, y, h) in enumerate(nodes, start=1):
        f.write("%d %.3f %.3f %.4f\n" % (nid, x, y, Cd))
print("drag.gr3: 常数 Cd=%.4f" % Cd)

# 垂向混合上下限（itur=3/4/5 时必读）：diffmin = 1e-6, diffmax = 1e-2 m2/s
for fname, val in [("diffmin.gr3", 1e-6), ("diffmax.gr3", 1e-2)]:
    with open(os.path.join(OUT, fname), "w") as f:
        f.write("2DV constant %s\n" % fname)
        f.write("%d %d\n" % (ne, nn))
        for nid, (x, y, h) in enumerate(nodes, start=1):
            f.write("%d %.3f %.3f %.6e\n" % (nid, x, y, val))
print("diffmin.gr3 / diffmax.gr3: 1e-6 / 1e-2")

# tvd.prop（itr_met>=3 且 baroclinic 时必读）：每单元一个标志，1 = 用 TVD/WENO
with open(os.path.join(OUT, "tvd.prop"), "w") as f:
    for eid in range(1, ne + 1):
        f.write("%d 1\n" % eid)
print("tvd.prop: %d 个单元全部用 TVD" % ne)

# ---------- 3. 垂向分层（S 坐标，底部加密）----------
with open(os.path.join(OUT, "vgrid.in"), "w") as f:
    f.write("%d\n" % 2)                  # ivcor=2 (SZ)，不能带行内注释
    f.write("%d 1 1.e6\n" % NLEV)         # nvrt kz h_s
    f.write("Z levels\n1  -1.e6\nS levels\n30. 0.7 5.\n")
    for k in range(1, NLEV + 1):
        f.write("%d %.6f\n" % (k, -1.0 + 1.0 * k / NLEV))
print("vgrid: %d 层 S 坐标" % NLEV)

# ---------- 4. 初始层结 ts.ic（由 N2 反演 T）----------
# 取 TJ-A1 列的 N2，按深度积分得到 dT/dz，再积成 T(z)
n2col = np.nan_to_num(N2[:, COL_TJA1].astype(float), nan=1e-6, posinf=1e-4)
n2col = np.clip(n2col, 1e-6, 2e-4)          # 上限 2e-4，避免 T 跨度失真
dz = np.abs(np.gradient(Z))
# dT/dz = -N2/(g*alpha)，alpha≈1.5e-4 1/K
alpha, g = 1.5e-4, 9.81
dTdz = -n2col / (g * alpha)
T_raw = np.cumsum(dTdz * dz)
span = T_raw[-1] - T_raw[0]
if abs(span) < 1e-6:
    T = np.linspace(6.0, 24.0, len(Z))
else:
    T = 24.0 + (T_raw - T_raw[0]) * ((6.0 - 24.0) / span)  # Z=0(表) 24 ℃ → Z=max(底) 6 ℃
S = np.linspace(34.9, 34.5, len(Z))         # 盐度贡献很小，取保守剖面

# 把 800 层抽到 50 层，写成"离底高度"递增的形式
sig = np.linspace(-Z.max(), 0.0, NLEV)  # z 坐标：0=表面，负值向下  # ivcor=2 下 ts.ic 用 sigma（-1=底，0=表）
zlev = -sig                        # 取正深度查 T/S
Tlev = np.interp(zlev, Z, T)
Slev = np.interp(zlev, Z, S)
with open(os.path.join(OUT, "ts.ic"), "w") as f:
    f.write("%d\n" % NLEV)
    for k in range(NLEV):
        f.write("%d %.6f %.4f %.4f\n" % (k + 1, sig[k], Tlev[k], Slev[k]))
print("ts.ic: T %.1f-%.1f ℃, S %.2f-%.2f" % (Tlev[0], Tlev[-1], Slev[0], Slev[-1]))

# ---------- 5. bctides.in（外海端 1 个开边界）----------
# 直接复用真实算例的分潮振幅/相位表，只把边界节点改成 NY 个
raw = open(TPL_BCT, encoding="utf-8", errors="ignore").read().splitlines()
i = 0
hdr = raw[i]; i += 1
ntip_line = raw[i]; ntip = int(ntip_line.split()[0]); i += 1
tip_block = []
for _ in range(ntip):
    name = raw[i].strip(); i += 1
    nums = raw[i].strip(); i += 1
    tip_block.append((name, nums))
nbfr_line = raw[i]; nbfr = int(nbfr_line.split()[0]); i += 1
freq_block = []
for _ in range(nbfr):
    name = raw[i].strip(); i += 1
    nums = raw[i].strip(); i += 1
    freq_block.append((name, nums))

# 找到第一个开边界块，学它的节点数/旗标与每分潮的每节点数值
nope = int(raw[i].split()[0]); i += 1
bnd_hdr = raw[i]; i += 1
npts0, flg = int(bnd_hdr.split()[0]), " ".join(bnd_hdr.split()[1:])
const_names = []
for _ in range(nbfr):
    cname = raw[i].strip(); i += 1
    vals = [raw[i + k].strip() for k in range(npts0)]
    i += npts0
    const_names.append((cname, vals[:NY]))

with open(os.path.join(OUT, "bctides.in"), "w") as f:
    f.write("1-Jan-2020 00:00:00 ! 15 day\n")
    f.write("%d 1000. ntip\n" % ntip)
    for name, nums in tip_block:
        f.write("%s\n%s\n" % (name, nums))
    f.write("%d nbfr\n" % nbfr)
    for name, nums in freq_block:
        f.write("%s\n%s\n" % (name, nums))
    f.write("1 nope\n")
    # ifltype=4：Flather 辐射边界（配 uv3D.th.nc 的 u_bc=0），只保留谐波水位 iettype=3
    flg_parts = flg.split()
    flg_new = " ".join([flg_parts[0], os.environ.get("IFLTYPE", "0")] + flg_parts[2:])
    f.write("%d %s ! 1 Open boundary\n" % (NY, flg_new))
    # 水位：每个分潮「分潮名 + 每节点 amp phase」
    for cname, vals in const_names:
        f.write("%s\n" % cname)
        for v in vals:
            f.write("%s\n" % v)
print("bctides: ntip=%d nbfr=%d, 边界 %d 节点, 分潮 %s"
      % (ntip, nbfr, NY, [c for c, _ in const_names]))

# ---------- 6. param.nml ----------
txt = open(TPL_NML, encoding="utf-8", errors="ignore").read()
def setp(txt, key, val):
    pat = re.compile(r"^(\s*%s\s*=\s*)([^\s!]+)" % re.escape(key), re.M)
    new, n = pat.subn(lambda m: m.group(1) + val, txt)
    if n == 0:
        print("  [警告] 未找到参数 %s，需手工补" % key)
    return new
RNDAY = os.environ.get("RNDAY", "15.")
for k, v in [("ibtp", "1"), ("rnday", RNDAY), ("dt", "3."), ("nspool", "1200"),
             ("start_year", "2020"), ("start_month", "1"), ("start_day", "1"),
             ("dramp", "2."), ("ihot", "0"), ("ics", "2"), ("ihfskip", "1200"), ("ishapiro", "0")]:
    txt = setp(txt, k, v)
txt = txt.replace("flag_ic(1) = 1", "flag_ic(1) = 2").replace("flag_ic(2) = 1", "flag_ic(2) = 2")
with open(os.path.join(OUT, "param.nml"), "w") as f:
    f.write(txt)
print("param.nml: ibtp=1 dt=3 rnday=%s nspool=1200 flag_ic=2" % RNDAY)
print("\n输出目录: %s" % OUT)
