#!/usr/bin/env python3
"""112_make_real_tsic.py —— 用 GLORYS 真实层结替换 ts.ic，生成对照算例

做法
----
读 results/real_strat.json 里该断面的季均 T(z)/S(z)，插值到原算例 ts.ic 的同一套
深度层上，其余文件（网格、垂向坐标、参数、开边界）原样复制。只改初始层结，A/B 干净。

ts.ic 是"单剖面全域复用"格式（该 build 不支持逐列层结），所以这里换的是
"整个断面用的那一条剖面"，不是逐列。

用法
----
python scripts/112_make_real_tsic.py r08 r07 r01
"""
import os, sys, json, shutil
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
FILES = ["hgrid.gr3", "hgrid.ll", "vgrid.in", "param.nml", "bctides.in",
         "drag.gr3", "diffmin.gr3", "diffmax.gr3", "tvd.prop", "uv3D.th.nc"]


def build(case):
    src = os.path.join(ROOT, "schism_2dv_" + case)
    dst = os.path.join(ROOT, "schism_2dv_%s_real" % case)
    d = json.load(open(os.path.join(RES, "real_strat.json")))["cases"][case]
    Z0 = np.array(d["z"]); T0 = np.array(d["T"]); S0 = np.array(d["S"])

    L = open(os.path.join(src, "ts.ic")).read().strip().split("\n")
    nvrt = int(L[0])
    rows = [l.split() for l in L[1:]]
    zold = np.array([float(r[1]) for r in rows])      # 负值，从深到浅

    # 断面最深点，保证 ts.ic 覆盖（否则 ABORT: node depth too big）
    g = open(os.path.join(src, "hgrid.gr3")).read().split("\n")
    nn = int(g[1].split()[0])
    H = np.array([float(l.split()[3]) for l in g[2:2 + nn]])
    Hmax = float(H.max())

    znew = zold.copy()
    if -znew.min() < Hmax - 1e-6:                      # 最深一层不够深
        znew[0] = -Hmax - 0.01
    depth = -znew                                     # 向下为正
    Tn = np.interp(depth, Z0, T0)                     # 超出范围取端值
    Sn = np.interp(depth, Z0, S0)
    Tn = np.clip(Tn, -2, 32)

    os.makedirs(dst, exist_ok=True)
    for f in FILES:
        s = os.path.join(src, f)
        if os.path.exists(s):
            shutil.copy2(s, os.path.join(dst, f))
    with open(os.path.join(dst, "ts.ic"), "w") as f:
        f.write("%d\n" % nvrt)
        for k in range(nvrt):
            f.write("%d %.6f %.5f %.4f\n" % (k + 1, znew[k], Tn[k], Sn[k]))
    print("%-8s -> %s  Hmax=%.0f  T %.1f→%.1f  S %.2f→%.2f  (原 S 恒 34.8)" % (
        case, os.path.basename(dst), Hmax, Tn.min(), Tn.max(), Sn.min(), Sn.max()))
    return dst


if __name__ == "__main__":
    for c in sys.argv[1:]:
        build(c)
