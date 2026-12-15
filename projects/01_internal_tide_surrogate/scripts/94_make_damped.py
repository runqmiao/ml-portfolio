# -*- coding: utf-8 -*-
"""94_make_damped.py —— 由 schism_2dv_r06gz 派生「带耗散」算例。

改动三处：
  1) 底摩擦 drag 0.0025 → 0.01（增强底边界层耗散）
  2) 两端加海绵层（elev/uv nudging，最大 1e-4 s^-1，40 km 内线性衰减）
  3) rnday 8 → 10 天，留足到达准稳态的时间
其余（网格、层结、边界强迫、输出间隔）完全不动，保证可比。

用法：94_make_damped.py [目标算例名]
"""
import os, sys, shutil, numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); PROJ = os.path.dirname(HERE)
SRC = os.path.join(PROJ, "schism_2dv_r06gz")
DST = os.path.join(PROJ, sys.argv[1] if len(sys.argv) > 1 else "schism_2dv_r06gz_damp")
DRAG = 0.01
SPONGE = 1.0e-4       # 1/s
LSP = 40.0            # 海绵层长度 km
RNDAY = 10.0


def nodes(fn):
    L = open(os.path.join(SRC, fn)).read().split("\n")
    ne, nn = map(int, L[1].split())
    ids = np.array([int(L[2 + i].split()[0]) for i in range(nn)])
    lx = np.array([float(L[2 + i].split()[1]) for i in range(nn)])
    ly = np.array([float(L[2 + i].split()[2]) for i in range(nn)])
    lv = np.array([float(L[2 + i].split()[3]) for i in range(nn)])
    return ne, nn, ids, lx, ly, lv


def write_gr3(fn, ne, ids, lx, ly, lv, title):
    with open(os.path.join(DST, fn), "w") as f:
        f.write(title + "\n%d %d\n" % (ne, len(ids)))
        for i in range(len(ids)):
            f.write("%d %.6f %.6f %.7e\n" % (ids[i], lx[i], ly[i], lv[i]))


if os.path.isdir(DST):
    shutil.rmtree(DST)
os.makedirs(DST)
for f in os.listdir(SRC):
    if f == "outputs" or not os.path.isfile(os.path.join(SRC, f)):
        continue
    shutil.copy(os.path.join(SRC, f), DST)
os.makedirs(os.path.join(DST, "outputs"))

# 1) 底摩擦
ne, nn, ids, lx, ly, lv = nodes("drag.gr3")
write_gr3("drag.gr3", ne, ids, lx, ly, np.full(nn, DRAG), "const drag.gr3")
print("drag: %.4f → %.4f（%d 节点）" % (0.0025, DRAG, nn))

# 2) 海绵层：只按沿断面的 x 坐标判定两端
xcol = lx[:nn // 2]
def sponge_val(x):                     # 0 在中段，1 在两端；hgrid 用的是米，先换成 km
    xk = x / 1000.0
    d = np.minimum(xk - xk[0], xk[-1] - xk)
    return SPONGE * np.clip(1 - d / LSP, 0, 1)
vals = np.concatenate([sponge_val(xcol), sponge_val(xcol)])
for fn, title in [("uv_nudge.gr3", "uv nudge"), ("elev_nudge.gr3", "elev nudge")]:
    write_gr3(fn, ne, ids, lx, ly, vals, title)
print("海绵层：%d 节点有松弛，峰值 %.1e s^-1，范围 %.0f km" % ((vals > 0).sum(), vals.max(), LSP))

# 3) 打开 nudging + 延长天数
p = open(os.path.join(DST, "param.nml")).read()
p = p.replace("  inu_elev = 0", "  inu_elev = 1").replace("  inu_uv = 0", "  inu_uv = 1")
p = p.replace("  rnday = 8 !total run time in days", "  rnday = %.1f !total run time in days" % RNDAY)
open(os.path.join(DST, "param.nml"), "w").write(p)
print("inu_elev/inu_uv = 1，rnday = %.1f 天" % RNDAY)
print("生成：", DST)
