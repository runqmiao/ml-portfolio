# -*- coding: utf-8 -*-
"""196_make_r11_sponge.py —— 在 r10 基础上加“陆坡海绵层”（inu_uv=1），生成 r11 算例。

目的（见 docs/13 §7 局限①）：
  r10 的盆地两端是硬边界，内潮在陆坡 x≈140–160 km 处被全反射回来，形成驻波、
  振幅放大 ~2.6 倍、能通量 4.7 → 32 kW/m。
  这里在陆坡（x=110–160 km）加一个只作用于速度（inu_uv）的 Rayleigh 阻尼海绵：
      sigma(x) = sigma_max * sin^2(pi (x-x1)/(x2-x1))   (x1<x<x2)
  —— 只在波动把能量带向坡折区的位置吸收，不碰深水区的入射波。
  为什么只 damp 速度、不 damp 水位（inu_elev=0）：
  水位里有 0.30 m 的正压潮信号，damp 水位会在海绵带里造出假的 η 梯度；
  速度里的正压分量在此带很小（|u_bt| 0.011–0.025 m/s，模型诊断值），
  Rayleigh 阻尼对它的影响可接受（跑完在诊断里核对正压潮沿程）。

定标：入射波穿过海绵带的“单程”衰减 ∫ sigma dx/c = S。
  Rayleigh 阻尼（du/dt = -sigma u）使波幅衰减 e^{-sigma t / 2}；
  理想往返衰减 e^{-S}。取 S = 2.5（sigma_max = 2.4e-4 1/s，sigma_max/omega_M2 = 1.7）。
  这里只定标、不保证——跑完由诊断图实测反射系数。

输出：
  <NEW>/schism_2dv_r11/            —— 输入文件全部拷自 r10，只改 param.nml inu_uv=1 + 新增 uv_nudge.gr3
  .../schism_2dv_r11/design_sponge.json
"""
import os, shutil, json
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
NEW = os.environ.get("CELT_DATA_ROOT",
                     "/Users/miaorunqiao/mrq/mrqq/haixing/Linear_Internal_Wave_model/new/celt-residual-nn")
SRC = os.path.join(NEW, "schism_2dv_r10")
DST = os.path.join(NEW, "schism_2dv_r11")

X1, X2 = 110.0, 160.0        # 海绵带（km）
S_TARGET = 2.5               # 单程 ∫sigma dx/c


def part(x):
    s = np.sin(np.pi * (x - X1) / (X2 - X1)) ** 2
    return np.where((x > X1) & (x < X2), s, 0.0)


def main():
    os.makedirs(DST, exist_ok=True)
    for f in ["bctides.in", "design.json", "diffmax.gr3", "diffmin.gr3", "drag.gr3",
              "hgrid.gr3", "param.nml", "pschism", "ts.ic", "tvd.prop", "uv3D.th.nc", "vgrid.in"]:
        shutil.copy2(os.path.join(SRC, f), os.path.join(DST, f))
    os.makedirs(os.path.join(DST, "outputs"), exist_ok=True)

    # --- 读 hgrid 拿 x（沿断面，深→浅）---
    L = open(os.path.join(DST, "hgrid.gr3")).read().split("\n")
    ne, np_ = (int(v) for v in L[1].split()[:2])
    nx = np_ // 2
    lon = np.array([float(L[2 + i].split()[1]) for i in range(nx)])
    lat = np.array([float(L[2 + i].split()[2]) for i in range(nx)])
    H = np.array([float(L[2 + i].split()[3]) for i in range(nx)])
    dl = np.diff(lon) * np.pi / 180 * np.cos(np.radians(0.5 * (lat[1:] + lat[:-1]))) * 6371.0
    dn = np.diff(lat) * np.pi / 180 * 6371.0
    x = np.concatenate([[0], np.cumsum(np.hypot(dl, dn))])   # km

    # --- c(H) 锚点（192 的 mode1 算过，这里按 H 线性插值，只用于定标 S）---
    Hs = np.array([80, 100, 250, 500, 1000, 1500, 2000, 3536.])
    cs = np.array([0.28, 0.43, 1.28, 1.79, 2.16, 2.33, 2.44, 2.60])
    c = np.interp(H, Hs, cs)
    S1 = np.trapezoid(part(x) / c, x * 1000.0)      # σ_max=1 时的 S
    sig_max = S_TARGET / S1
    sig = sig_max * part(x)

    # --- uv_nudge.gr3（格式见 schism_init.F90:3664–3687：title, ne np, 每节点 i x y σ）---
    with open(os.path.join(DST, "uv_nudge.gr3"), "w") as f:
        f.write("r11 uv sponge (inu_uv=1), sigma in 1/s\n")
        f.write("%d %d\n" % (ne, np_))
        for i in range(np_):
            j = i % nx
            f.write("%d %.8f %.8f %.6e\n" % (i + 1, float(lon[j]), float(lat[j]), float(sig[j])))

    # --- param.nml: inu_uv 0 -> 1 ---
    p = os.path.join(DST, "param.nml")
    s = open(p).read()
    assert "\n  inu_uv = 0" in s
    s = s.replace("\n  inu_uv = 0", "\n  inu_uv = 1")
    open(p, "w").write(s)

    info = dict(x1_km=X1, x2_km=X2, sigma_max=float(sig_max), S_target=S_TARGET,
                S_actual=float(np.trapezoid(sig / c, x * 1000.0)),
                sigma_dt=float(sig_max * 5.0),
                note="inu_uv=1; sigma(x)=sigma_max sin^2(pi(x-x1)/(x2-x1)); inu_elev=0")
    json.dump(info, open(os.path.join(DST, "design_sponge.json"), "w"), indent=1)
    print("r11 已建：", DST)
    print("  sigma_max = %.3e 1/s, sigma_max*dt=%.2e, S=%.2f" % (sig_max, sig_max * 5, info["S_actual"]))
    print("  sigma 最大节点 x=%.1f km (H=%.0f m)" % (x[np.argmax(sig)], H[np.argmax(sig)]))


if __name__ == "__main__":
    main()