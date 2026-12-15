#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
21_make_uv_bc.py
给 Flather 开边界补上入射流速 u_bc（原来 u_bc=0，边界只留辐射项，入射能量没有来源）。

做法（可复现，无外部数据）：
1. 从 bctides.in 的开边界块读出 8 个分潮在 2 个边界节点上的振幅/相位；
2. 合成边界水位 η_bc(t) = Σ A_i cos(ω_i t − φ_i)（ω 取 bctides 头部的角频率）；
3. 正入射前进波关系 u_bc = s·sqrt(g/H)·η_bc，H 取该断面深水端水深；
4. 按 uv3D.th.nc 的既有约定写出（float32 + 经典 CDF + 维度声明反写）。

用法：
  ~/anaconda3/envs/pyschism/bin/python scripts/21_make_uv_bc.py 15 1     # 15 天, s=+1
  ~/anaconda3/envs/pyschism/bin/python scripts/21_make_uv_bc.py 15 -1    # 反向（符号测试）
"""
import os
import re
import sys
import numpy as np
import netCDF4 as nc

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CASE = os.path.join(ROOT, "schism_2dv")
DAYS = float(sys.argv[1]) if len(sys.argv) > 1 else 3.0
SIGN = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0
DT, NLEV = 3600.0, 50
NT = int(np.ceil(DAYS * 86400 / DT)) + 2
G = 9.81

OMEGA = {"Q1": 6.495854130e-05, "O1": 6.759774407e-05, "P1": 7.252294576e-05,
         "K1": 7.292115851e-05, "N2": 1.378796998e-04, "M2": 1.405189028e-04,
         "S2": 1.454441043e-04, "K2": 1.458423170e-04}

# ---- 读 bctides 的节点块（"nbfr ntip" 行之后，直到文件末尾）----
txt = open(os.path.join(CASE, "bctides.in"), encoding="utf-8").read().splitlines()
i0 = None
for k, line in enumerate(txt):
    if re.match(r"^\s*2\s+3\s+4\s", line):      # ifltype 行
        i0 = k + 1
        break
amp, pha = {}, {}
k = i0
while k < len(txt):
    name = txt[k].strip()
    if name == "":
        k += 1
        continue
    if name.lower() in ("m2", "s2", "k2", "n2", "k1", "o1", "p1", "q1"):
        key = name.upper()
        a, p = [], []
        for j in range(1, 3):
            parts = txt[k + j].split()
            a.append(float(parts[0])); p.append(float(parts[1]))
        amp[key] = np.array(a); pha[key] = np.array(p)
        k += 3
    else:
        k += 1

names = sorted(amp.keys())
NODES = len(amp[names[0]])
print("读到边界节点数 %d，分潮 %s" % (NODES, ", ".join(names)))
tot = sum(amp[n] for n in names)
print("边界水位各分潮振幅合计: " + ", ".join("节点%d %.3f m" % (j + 1, tot[j]) for j in range(NODES)))

# ---- 合成 η(t)，并换算 u_bc ----
tt = np.arange(NT) * DT
eta = np.zeros((NT, NODES))
for n in names:
    eta += (np.cos(np.outer(tt, np.full(NODES, OMEGA[n])) -
                   np.deg2rad(pha[n])[None, :]) * amp[n][None, :])

# 深水端水深（hgrid 第 1 节）——直接从 vgrid/hgrid 里取太啰嗦，这里用 npz 的 H_profile 端值
NPZ = os.path.normpath(os.path.join(ROOT, "..", "验证",
                                    "section_start116_20p5_pass_TJA1_250km_1024pts_results.npz"))
Hp = np.load(NPZ)["H_profile"].astype(float)
H_bc = float(max(Hp[0], Hp[-1]))
print("深水端水深 H_bc = %.1f m，sqrt(g/H) = %.4f s/m" % (H_bc, np.sqrt(G / H_bc)))

u_bc = SIGN * np.sqrt(G / H_bc) * eta            # (NT, NODES)
print("u_bc 振幅 %.4f m/s（应为 η·sqrt(g/H) 量级）" % np.abs(u_bc).max())

# ---- 写 uv3D.th.nc（与 06 脚本同一套约定）----
path = os.path.join(CASE, "uv3D.th.nc")
ds = nc.Dataset(path, "w", format="NETCDF3_64BIT_OFFSET")
ds.createDimension("nComponents", 2)
ds.createDimension("nLevels", NLEV)
ds.createDimension("nOpenBndNodes", NODES)
ds.createDimension("time", NT)
v = ds.createVariable("time_step", "f4"); v.assignValue(np.float32(DT))
v = ds.createVariable("time_series", "f4",
                      ("time", "nOpenBndNodes", "nLevels", "nComponents"))
v[:, :, :, 0] = np.repeat(u_bc[:, None, :], NLEV, axis=1)
v[:, :, :, 1] = 0.0
v.units = "m/s"
v = ds.createVariable("time", "f4", ("time",)); v[:] = tt.astype(np.float32)
ds.close()
print("已写 %s：%d 帧 × %d 节点 × %d 层（u_bc 全深度同值，v=0）"
      % (path, NT, NODES, NLEV))
