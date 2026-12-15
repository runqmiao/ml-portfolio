#!/usr/bin/env python3
"""生成与 r09 完全同配置（层结/边界/层数/dt 不变）的地形变体算例。

目的：多断面训练需要所有断面处于同一物理状态。现有的 r01/r08 用的是
ntip=1 + 各自层结，与 r09（ntip=0，只有边界 M2 强迫）不可比，迁移必然失败。
这里只改地形，其余配置原样复刻 r09。

用法：
    python 139_gen_variants.py                # 生成 6 个变体
    python 139_gen_variants.py --only v1 v3
"""
import argparse, os, shutil
import numpy as np

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(PROJ, "schism_2dv_r09")

# 需要原样复刻的配置（不含 outputs / 日志 / 二进制）
COPY = ["bctides.in", "ts.ic", "vgrid.in", "param.nml", "tvd.prop",
        "diffmax.gr3", "diffmin.gr3", "drag.gr3", "uv3D.th.nc"]


def read_hgrid(path):
    """返回 (header, ne, nn, nodes, elems, tail)。tail 是单元之后的开边界等段落，原样保留。"""
    L = open(path).read().splitlines()
    header, (ne, nn) = L[0], [int(v) for v in L[1].split()[:2]]
    nodes = []
    for i in range(2, 2 + nn):
        p = L[i].split()
        nodes.append((int(p[0]), float(p[1]), float(p[2]), float(p[3])))
    elems = [L[i] for i in range(2 + nn, 2 + nn + ne)]   # 原样保留（含第 4 个节点）
    tail = L[2 + nn + ne:]
    return header, ne, nn, nodes, elems, tail


def remap(H, scale=1.0, shift=0.0, amp=0.0, nwave=2.0, smooth=0):
    """保持 r09 地形形状的小幅扰动（线性插值，不扭曲坡度）。

    scale  : 整体缩放（<1 变浅，避免超过 ts.ic 的最大深度）
    shift  : 沿断面平移（格点数）
    amp    : 中段正弦起伏的相对幅度
    smooth : 滑动平均窗口（平滑掉小尺度起伏）
    """
    n = len(H)
    s = np.linspace(0, 1, n)
    Hs = H.copy()
    if smooth:
        k = int(smooth) // 2
        Hs = np.convolve(Hs, np.ones(2 * k + 1) / (2 * k + 1), mode="same")
        Hs[:k] = H[:k]; Hs[-k:] = H[-k:]
    if shift:
        # 镜像延拓：越界部分反射回域内，避免生成完美平底（会让 SCHISM 初始化 SIGBUS）
        ss = s - shift / n
        ss = np.abs(ss)
        ss = np.where(ss > 1.0, 2.0 - ss, ss)
        Hs = np.interp(ss, s, Hs)
    Hn = Hs * scale
    if amp > 0:
        # 起伏只加在中段（0.2–0.9），两端保持边界条件不变
        w = np.clip((s - 0.15) / 0.1, 0, 1) * np.clip((0.92 - s) / 0.1, 0, 1)
        Hn = Hn * (1.0 + amp * w * np.sin(2 * np.pi * nwave * s + 0.7))
    return np.clip(Hn, 25.0, H.max())


def write_case(name, Hnew, nodes, elems, header, ne, nn, tail):
    nx = len(Hnew)
    dst = os.path.join(PROJ, name)
    if os.path.isdir(dst):
        print("  已存在，跳过：", name)
        return dst
    os.makedirs(dst)
    for f in COPY:
        s = os.path.join(SRC, f)
        if os.path.exists(s):
            shutil.copy2(s, dst)

    out = [header, "%d %d" % (ne, nn)]
    for i, (nid, lon, lat, _) in enumerate(nodes):
        out.append("%d %.8f %.8f %.4f" % (nid, lon, lat, Hnew[i % nx]))
    out.extend(elems)
    out.extend(tail)                      # 开边界 / 陆地 / 流速节点段，节点编号未变，原样照抄
    open(os.path.join(dst, "hgrid.gr3"), "w").write("\n".join(out) + "\n")
    # hgrid.ll 用同一份（经纬度未变）
    shutil.copy2(os.path.join(dst, "hgrid.gr3"), os.path.join(dst, "hgrid.ll"))
    dx = 1000.0
    print("  %-16s H %.0f→%.0f  最大坡度 %.2f°" %
          (name, Hnew[0], Hnew[-1],
           np.degrees(np.arctan(np.max(np.abs(np.gradient(Hnew))) / dx))))
    return dst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=None)
    args = ap.parse_args()

    header, ne, nn, nodes, elems, tail = read_hgrid(os.path.join(SRC, "hgrid.gr3"))
    H2 = np.array([n[3] for n in nodes])
    nx = nn // 2                      # 两行节点深度相同，只取第一行当地形
    H = H2[:nx]
    print("模板 r09：nn=%d（%d×2）ne=%d  H %.0f→%.0f" % (nn, nx, ne, H[0], H[-1]))

    # 6 个变体：坡度缩放 × 平移 × 起伏
    variants = {
        "schism_2dv_v1": dict(scale=0.92),                      # 整体变浅 8%
        "schism_2dv_v2": dict(scale=0.80),                      # 整体变浅 20%
        "schism_2dv_v3": dict(shift=15),                        # 地形向深端移 15 格
        "schism_2dv_v4": dict(shift=-15),                       # 地形向浅端移
        "schism_2dv_v5": dict(amp=0.05, nwave=2.0),             # 中段起伏（长波）
        "schism_2dv_v6": dict(amp=0.05, nwave=3.5),             # 中段起伏（短波）
    }
    if args.only:
        variants = {k: v for k, v in variants.items() if k.replace("schism_2dv_", "") in args.only}

    for name, kw in variants.items():
        Hn = remap(H, **kw)
        write_case(name, Hn, nodes, elems, header, ne, nn, tail)


if __name__ == "__main__":
    main()
