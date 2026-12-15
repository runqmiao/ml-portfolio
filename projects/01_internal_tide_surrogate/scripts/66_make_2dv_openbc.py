#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""66_make_2dv_openbc.py —— 两端开放（Flather 辐射）的干净真值算例

在 schism_2dv_truth_sponge2（30 km/3e-4 海绵）基础上：
  - 把浅端（x=0，H≈560 m）从陆墙改成第二个开边界，节点 [1, 252]
  - 深端保持 M2 谐波入射（amp 0.335667, pha 73.0834）
  - 浅端用 Flather + eta_ext=0（纯吸收：让传过去的波直接排出去，不反射回来）
  - 保留两端海绵（inu_elev/inu_uv=1）

输出目录：schism_2dv_openbc/
"""
import os, re, shutil, numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); PROJ = os.path.dirname(HERE)
SRC = os.path.join(PROJ, "schism_2dv_truth_sponge2")
OUT = os.path.join(PROJ, "schism_2dv_openbc")

os.makedirs(OUT, exist_ok=True)
for fn in ["hgrid.ll", "vgrid.in", "ts.ic", "drag.gr3", "diffmin.gr3", "diffmax.gr3",
           "tvd.prop", "uv3D.th.nc", "elev_nudge.gr3", "uv_nudge.gr3", "param.nml"]:
    shutil.copy2(os.path.join(SRC, fn), os.path.join(OUT, fn))

# ---------- hgrid.gr3：加第二个开边界 ----------
L = open(os.path.join(SRC, "hgrid.gr3")).read().split("\n")
ne, nn = map(int, L[1].split())
i = 2 + nn + ne
nope = int(L[i].split()[0]); i += 1
neta = int(L[i].split()[0]); i += 1
assert nope == 1 and neta == 2
segcnt = int(L[i].split()[0]); i += 1                        # 段内节点数 = 2
open_ids = [int(L[i + j].split()[0]) for j in range(segcnt)]  # 251, 502
i += segcnt
nland = int(L[i].split()[0]); i += 1
nvel = int(L[i].split()[0]); i += 1
lands = []
for k in range(nland):
    cnt = int(L[i].split()[0]); i += 1
    lands.append([int(L[i + j].split()[0]) for j in range(cnt)]); i += cnt
tail = L[i:]

new_head = L[:2 + nn + ne]
new_head.append("2 !nope")
new_head.append("4 !neta")
# 深端
new_head += ["2", "251", "502"]
# 浅端
new_head += ["2", "1", "252"]
# 陆地：去掉两端的 1 / 252
new_lands = [[n for n in seg if n not in (1, 252)] for seg in lands]
new_head.append("%d !nland" % len(new_lands))
new_head.append("%d !nvel" % sum(len(s) for s in new_lands))
for seg in new_lands:
    new_head.append(str(len(seg)))
    new_head += [str(n) for n in seg]
open(os.path.join(OUT, "hgrid.gr3"), "w").write("\n".join(new_head + tail))

# ---------- bctides.in：两个边界 ----------
bt = open(os.path.join(SRC, "bctides.in")).read().rstrip().split("\n")
head = bt[:8]                       # 到 "1 nope" 之前（含 ntip/nbfr）
assert head[-1].strip().startswith("1") and "nope" in head[-1]
body = bt[8:]
new_bt = head[:-1] + ["2 nope",
                      "2 3 4 0 0 ! deep end: harmonic M2 + Flather",
                      "m2", "0.335667 73.0834130", "0.335667 73.0834130",
                      "2 2 4 0 0 ! shallow end: eta_ext=0, pure absorber",
                      "0.0"]
open(os.path.join(OUT, "bctides.in"), "w").write("\n".join(new_bt) + "\n")

print("已生成 %s" % OUT)
print("开边界节点：深端 %s，浅端 [1, 252]；陆地段长度 %s" %
      (open_ids, [len(s) for s in new_lands]))
