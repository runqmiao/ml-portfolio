# -*- coding: utf-8 -*-
"""182_make_msacs2_case.py —— 沿 135° 陡坡带建断面，穿过 Buoy1（1614 m）。

为什么换断面
------------
116°E 经向断面（176 建的）是一条**均匀缓坡**（坡度中位 0.81%、最大 2.02%），
内潮几乎不被激发——模式结果 M2 只有 0.03 m/s、且集中在两端 20 km，中间 155 km 近似为零。
对照 TJA1 断面：最大坡度 7.76%、断面内有陡坎，M2 有 0.10–0.20 m/s。差别就在坡度。

本断面沿 Buoy1 的 135°（东南）方向，该方向 150 km 内最大坡度 7.40%：
  (20.35N, 115.35E, 414 m) → (18.72N, 117.02E, 3844 m)，长 251 km，max 8.26%
  Buoy1 (19.673N, 116.001E) 落在 x=98 km 处，H=1626 m（实测 1613–1614 m）

为什么是这条线
-------------
前面 07 文档确认：MASCS 锚系大多在 3700–3900 m 深海盆，而 TJA1 断面只有 560–2750 m，
深度对不上，定量对比不成立。

沿 116.0°E 取经向断面（20.6°N → 19.0°N）：
  * Buoy1 在 (19.673°N, 116.001°E)，水深 1613 m —— **正好落在断面上**
  * 水深 478 → 2973 m 连续，无陆地
  * ADCP 测 14–246 m，与断面同位置、同分层可比

这才是能写进论文的对比：同位置、同水深、同层。

做法：与 153 完全同构（v1 作模板，只换网格），生成 schism_2dv_msacs。
与旧代码隔离：新脚本、新算例目录、新断面文件，不覆盖任何已有内容。

用法：
  python 176_make_msacs_case.py            # dx=dy=1000 m
  python 176_make_msacs_case.py --dx 800
"""
import os, shutil, argparse
import numpy as np
from scipy.interpolate import RegularGridInterpolator

HERE = os.path.dirname(os.path.abspath(__file__)); PROJ = os.path.dirname(HERE)
NEW = os.path.dirname(PROJ)
TPL = os.path.join(PROJ, "schism_2dv_v1")
OUT = os.path.join(PROJ, "schism_2dv_msacs2")
SEC = os.path.join(NEW, "section_msacs2_135deg_20p35N_18p72N.txt")

COPY = ["vgrid.in", "param.nml", "ts.ic", "bctides.in", "tvd.prop",
        "uv3D.th.nc", "pschism"]

P0 = (20.35, 115.35)   # 浅端（NW）
P1 = (18.72, 117.02)   # 深端（SE）


def make_section(npts=1024):
    """沿 116°E 采样，写 lon,lat,depth（depth 取负）。"""
    b = np.load(os.path.join(PROJ, "data", "real", "scs_public", "bathy_scs_005.npz"))
    f = RegularGridInterpolator((b["lat"], b["lon"]), -b["H"], bounds_error=False)
    las = np.linspace(P0[0], P1[0], npts)
    los = np.linspace(P0[1], P1[1], npts)
    H = np.array([float(f([[la, lo]])[0]) for la, lo in zip(las, los)])
    # 去掉可能的陆地/异常（插值边界）
    if (H < 5).any():
        print("  [警告] 有 %d 个点水深 < 5 m，做下限截断" % int((H < 5).sum()))
        H = np.maximum(H, 5.0)
    with open(SEC, "w") as fh:
        for la, lo, h in zip(las, los, H):
            fh.write("%.6f,%.6f,%.3f\n" % (lo, la, -h))
    print("断面文件：%s（%d 点，水深 %.0f–%.0f m）" % (SEC, npts, H.min(), H.max()))
    return las, H


def read_section(path):
    d = np.loadtxt(path, delimiter=",")
    lon, lat, dep = d[::-1, 0], d[::-1, 1], -d[::-1, 2]     # 反转 → x=0 为深端
    R = 6371000.0
    p = np.radians(lat)
    dl = np.radians(np.diff(lon)); dp = np.diff(p)
    seg = R * np.hypot(dp, np.cos(0.5 * (p[1:] + p[:-1])) * dl)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    return lon, lat, dep, s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dx", type=float, default=1000.0)
    ap.add_argument("--dy", type=float, default=1000.0)
    ap.add_argument("--section-only", action="store_true")
    args = ap.parse_args()

    make_section()
    if args.section_only:
        return

    lon, lat, dep, s = read_section(SEC)
    L = s[-1]
    n = int(round(L / args.dx)) + 1
    sn = np.linspace(0, L, n)
    lons, lats, Hs = np.interp(sn, s, lon), np.interp(sn, s, lat), np.interp(sn, s, dep)

    print("MSACS 断面：%d 点  H %.0f → %.0f m  全长 %.1f km  间距 %.0f m"
          % (n, Hs[0], Hs[-1], L / 1000, args.dx))
    print("  起止：%.3fE %.3fN → %.3fE %.3fN" % (lons[0], lats[0], lons[-1], lats[-1]))
    print("  水深 %.0f–%.0f m" % (Hs.min(), Hs.max()))

    run, best = 1, 1
    for i in range(1, n):
        run = run + 1 if abs(Hs[i] - Hs[i - 1]) < 1e-6 else 1
        best = max(best, run)
    print("  最长同深游程：%d" % best)
    if best > 5:
        print("  [警告] 同深游程过长（>5），SCHISM 初始化可能崩")

    # Buoy1 是否落在断面上
    i_b1 = np.argmin(np.abs(lons - 116.001) + np.abs(lats - 19.673))
    print("  Buoy1 对应第 %d 点  x=%.1f km  H=%.0f m" % (i_b1, sn[i_b1] / 1000, Hs[i_b1]))

    os.makedirs(OUT, exist_ok=True)
    for f in COPY:
        src = os.path.join(TPL, f)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(OUT, f))
            if f == "pschism":
                os.chmod(os.path.join(OUT, f), 0o755)
        else:
            print("  [缺] %s" % f)

    nelem, nnode = n - 1, 2 * n
    lines = ["MSACS 116E 2DV section", "%d %d" % (nelem, nnode)]
    for i in range(n):
        lines.append("%d %.8f %.8f %.4f" % (i + 1, lons[i], lats[i], Hs[i]))
    # 断面是南北走向 → 横向偏移必须加在经度上（加到纬度会得到零面积单元）
    dlon = args.dy / (111000.0 * np.cos(np.radians(lats)))
    for i in range(n):
        lines.append("%d %.8f %.8f %.4f" % (n + i + 1, lons[i] + dlon[i], lats[i], Hs[i]))
    for k in range(1, nelem + 1):
        lines.append("%d 4 %d %d %d %d" % (k, k, k + n, k + n + 1, k + 1))
    lines += ["2 !nope", "4 !neta", "2", "1", "%d" % (n + 1), "2", "%d" % n, "%d" % (2 * n)]
    land1 = list(range(2, n)); land2 = list(range(n + 2, 2 * n))
    lines += ["2 !nland", "%d !nvel" % (len(land1) + len(land2)),
              "%d" % len(land1)] + ["%d" % i for i in land1] + \
             ["%d" % len(land2)] + ["%d" % i for i in land2]
    for name in ["hgrid.gr3", "hgrid.ll"]:
        with open(os.path.join(OUT, name), "w") as fh:
            fh.write("\n".join(lines) + "\n")

    for name, val in [("drag.gr3", "0.0025"), ("diffmax.gr3", "1.0"), ("diffmin.gr3", "1.0e-6")]:
        L2 = ["const %s" % name, "%d %d" % (nelem, nnode)]
        for i in range(n):
            L2.append("%d %.8f %.8f %s" % (i + 1, lons[i], lats[i], val))
        for i in range(n):
            L2.append("%d %.8f %.8f %s" % (n + i + 1, lons[i] + dlon[i], lats[i], val))
        with open(os.path.join(OUT, name), "w") as fh:
            fh.write("\n".join(L2) + "\n")

    od = os.path.join(OUT, "outputs")
    if os.path.isdir(od):
        shutil.rmtree(od)
    os.makedirs(od)
    print("\n已写 %s" % OUT)
    print("  单元 %d 节点 %d" % (nelem, nnode))
    print("  跑法：cd %s && mpirun -np 6 ./pschism 4" % OUT)


if __name__ == "__main__":
    main()
