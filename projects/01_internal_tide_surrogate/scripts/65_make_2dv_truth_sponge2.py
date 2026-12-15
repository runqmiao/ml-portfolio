#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
59_make_2dv_truth_sponge.py
在 schism_2dv_truth（单 M2 ×1.5、DX=1 km）基础上加吸收海绵层，生成 schism_2dv_truth_sponge2/：
  - 两端各 20 km 海绵层：松弛系数 0 → 5e-5 s^-1（e-folding ≈ 5.5 h）线性渐增
  - inu_elev=1 / inu_uv=1，生成 elev_nudge.gr3 / uv_nudge.gr3
  - 正压跨 20 km 只需几分钟（阻尼 <2%），斜压跨 20 km 要 18–55 h（阻尼 e^-3 ~ e^-10）
用法：~/anaconda3/envs/pyschism/bin/python scripts/59_make_2dv_truth_sponge.py
"""
import os, re, shutil, numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); PROJ = os.path.dirname(HERE)
SRC = os.path.join(PROJ, "schism_2dv_truth")
OUT = os.path.join(PROJ, "schism_2dv_truth_sponge2")
SPONGE_KM, RMAX = 30.0, 3e-4

os.makedirs(OUT, exist_ok=True)
for fn in ["hgrid.gr3", "hgrid.ll", "vgrid.in", "ts.ic", "drag.gr3",
           "diffmin.gr3", "diffmax.gr3", "tvd.prop", "uv3D.th.nc", "bctides.in"]:
    shutil.copy2(os.path.join(SRC, fn), os.path.join(OUT, fn))

# 网格：nx=251, ny=2，节点按 j*nx+i，1-based
lines = open(os.path.join(SRC, "hgrid.gr3")).read().split("\n")
ne, nn = map(int, lines[1].split()); nx = nn // 2
xs = np.array([float(lines[2 + i].split()[1]) for i in range(nn)])
ys = np.array([float(lines[2 + i].split()[2]) for i in range(nn)])
L = xs.max() - xs.min()
s_km = (xs - xs.min()) / L * 250.0          # 列号即公里（DX=1 km）
coef = np.zeros(nn)
for i in range(nn):
    d = min(s_km[i], 250.0 - s_km[i])
    coef[i] = RMAX * max(0.0, (SPONGE_KM - d) / SPONGE_KM) ** 2   # 二次渐增，边界处最强

for name in ["elev_nudge.gr3", "uv_nudge.gr3"]:
    with open(os.path.join(OUT, name), "w") as f:
        f.write("nudge coefficient for %s (1/s), sponge %.0f km at both ends\n" % (name, SPONGE_KM))
        f.write("%d %d\n" % (ne, nn))
        for i in range(nn):
            f.write("%d %.6f %.6f %.6e\n" % (i + 1, xs[i], ys[i], coef[i]))

txt = open(os.path.join(SRC, "param.nml"), encoding="utf-8", errors="ignore").read()
def setp(t, k, v):
    return re.sub(r"^(\s*%s\s*=\s*)([^\s!]+)" % re.escape(k), lambda m: m.group(1) + v, t, count=1, flags=re.M)
txt = setp(txt, "inu_elev", "1")
txt = setp(txt, "inu_uv", "1")
txt = setp(txt, "rnday", "12.0")
open(os.path.join(OUT, "param.nml"), "w").write(txt)

print("已生成 %s：海绵 %0.f km×2，最大系数 %.1e /s（%.1f h），校验 relax*dt=%.3f"
      % (OUT, SPONGE_KM, coef.max(), 1 / coef.max() / 3600, coef.max() * 5.0))
print("边界/中段系数：%.2e / %.2e" % (coef[0], coef[nn // 2]))
