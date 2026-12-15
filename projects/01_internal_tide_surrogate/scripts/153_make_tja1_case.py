"""153_make_tja1_case.py —— 以 v1 为模板生成 TJA1 断面的 SCHISM 2DV 算例

为什么做 TJA1：MASCS 锚系阵列（2014–2015，南海北部）中 Buoy1 距 TJA1 断面仅 88 km、
Buoy4 距 96 km，而 r09 断面离最近锚系 422 km，无法和实测比对。

做法：
  - 模板用 schism_2dv_v1（这是唯一一套完整可跑的 2 2 3 流速边界配置）
  - 只重写 hgrid.gr3 / hgrid.ll / drag.gr3 / diffmax.gr3 / diffmin.gr3 的网格与深度
  - vgrid.in、param.nml、ts.ic、bctides.in、tvd.prop、uv3D.th.nc、pschism 原样复制
    （uv3D.th.nc 只依赖 4 个开边界节点，与内部网格无关）

用法：
  python 153_make_tja1_case.py            # 生成 schism_2dv_tja1/
  python 153_make_tja1_case.py --dx 1000  # 指定水平间距（m）
"""
import os, shutil, argparse
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(HERE)
NEW = os.path.dirname(PROJ)

TPL = os.path.join(PROJ, "schism_2dv_v1")
OUT = os.path.join(PROJ, "schism_2dv_tja1")
SEC = os.path.join(NEW, "section_start116_20p5_pass_TJA1_250km_1024pts.txt")

# 从模板复制的文件（与网格无关）
COPY = ["vgrid.in", "param.nml", "ts.ic", "bctides.in", "tvd.prop",
        "uv3D.th.nc", "pschism"]


def read_section(path):
    """读 lon,lat,depth（depth 为负）。返回沿断面的累积距离（m）。

    注意：SCHISM 单元的连接顺序要求 x 从深端指向浅端（与 r09/v1 一致，
    它们是东→西排列）。TJA1 原始数据是西→东（浅→深），这里直接反转，
    使 x=0 为深端。否则单元面积会算成负的。
    """
    d = np.loadtxt(path, delimiter=",")
    lon, lat, dep = d[::-1, 0], d[::-1, 1], -d[::-1, 2]
    R = 6371000.0
    p = np.radians(lat)
    dl = np.radians(np.diff(lon))
    dp = np.diff(p)
    seg = R * np.hypot(dp, np.cos(0.5 * (p[1:] + p[:-1])) * dl)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    return lon, lat, dep, s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dx", type=float, default=1000.0, help="沿断面间距 (m)")
    ap.add_argument("--dy", type=float, default=1000.0, help="横向间距 (m)")
    args = ap.parse_args()

    lon, lat, dep, s = read_section(SEC)
    L = s[-1]
    n = int(round(L / args.dx)) + 1
    sn = np.linspace(0, L, n)

    lons = np.interp(sn, s, lon)
    lats = np.interp(sn, s, lat)
    Hs = np.interp(sn, s, dep)

    print("TJA1 断面：%d 点  H %.0f → %.0f m  全长 %.1f km  间距 %.0f m"
          % (n, Hs[0], Hs[-1], L / 1000, args.dx))
    print("  起止：%.3fE %.3fN → %.3fE %.3fN" % (lons[0], lats[0], lons[-1], lats[-1]))
    print("  水深范围 %.0f–%.0f m，最浅 %.0f m" % (Hs.min(), Hs.max(), Hs.min()))

    # 同深游程检查（v3 崩过的教训）
    run, best = 1, 1
    for i in range(1, n):
        run = run + 1 if abs(Hs[i] - Hs[i - 1]) < 1e-6 else 1
        best = max(best, run)
    print("  最长同深游程：%d 个节点" % best)
    if best > 5:
        print("  [警告] 同深游程过长（>5），SCHISM 初始化可能崩")

    os.makedirs(OUT, exist_ok=True)
    for f in COPY:
        src = os.path.join(TPL, f)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(OUT, f))
            if f == "pschism":
                os.chmod(os.path.join(OUT, f), 0o755)
        else:
            print("  [缺] %s 不存在，跳过" % f)

    nelem = n - 1
    nnode = 2 * n

    # ---- hgrid.gr3 ----
    lines = ["TJA1 2DV section", "%d %d" % (nelem, nnode)]
    for i in range(n):
        lines.append("%d %.8f %.8f %.4f" % (i + 1, lons[i], lats[i], Hs[i]))
    for i in range(n):
        ilat = 1.0
        lines.append("%d %.8f %.8f %.4f" % (n + i + 1, lons[i], lats[i] + ilat * args.dy / 111000.0, Hs[i]))
    # 单元：k 4 k (k+n) (k+n+1) (k+1)
    for k in range(1, nelem + 1):
        lines.append("%d 4 %d %d %d %d" % (k, k, k + n, k + n + 1, k + 1))
    # 开边界
    lines.append("2 !nope")
    lines.append("4 !neta")
    lines.append("2")
    lines.append("1")
    lines.append("%d" % (n + 1))
    lines.append("2")
    lines.append("%d" % n)
    lines.append("%d" % (2 * n))
    # 陆地边界：两段（第一行的 2..n-1，第二行的 n+2..2n-1）
    # 开边界节点是 1、n（第一行两端）与 n+1、2n（第二行两端）
    land1 = list(range(2, n))
    land2 = list(range(n + 2, 2 * n))
    lines.append("2 !nland")
    lines.append("%d !nvel" % (len(land1) + len(land2)))
    lines.append("%d" % len(land1))
    for i in land1:
        lines.append("%d" % i)
    lines.append("%d" % len(land2))
    for i in land2:
        lines.append("%d" % i)
    with open(os.path.join(OUT, "hgrid.gr3"), "w") as f:
        f.write("\n".join(lines) + "\n")

    # ---- hgrid.ll（经纬度版，同结构）----
    with open(os.path.join(OUT, "hgrid.ll"), "w") as f:
        f.write("\n".join(lines) + "\n")

    # ---- drag / diffmax / diffmin ----
    for name, val in [("drag.gr3", "0.0025"), ("diffmax.gr3", "1.0"), ("diffmin.gr3", "1.0e-6")]:
        L2 = ["const %s" % name, "%d %d" % (nelem, nnode)]
        for i in range(n):
            L2.append("%d %.8f %.8f %s" % (i + 1, lons[i], lats[i], val))
        for i in range(n):
            L2.append("%d %.8f %.8f %s" % (n + i + 1, lons[i], lats[i] + args.dy / 111000.0, val))
        with open(os.path.join(OUT, name), "w") as f:
            f.write("\n".join(L2) + "\n")

    # 清理旧输出
    od = os.path.join(OUT, "outputs")
    if os.path.isdir(od):
        shutil.rmtree(od)
    os.makedirs(od)

    print("\n已写 %s" % OUT)
    print("  单元 %d  节点 %d  层数 61" % (nelem, nnode))
    print("  跑法：cd %s && mpirun -np 6 ./pschism 4" % OUT)


if __name__ == "__main__":
    main()
