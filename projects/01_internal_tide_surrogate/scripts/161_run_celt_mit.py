#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""161_run_celt_mit.py —— 每条 MITgcm 断面跑线性 CELT，复标定 α 后给残差。

流程（沿用 20_celt_residual.py 的口径）：
 1) MIT u(t) 逐格点最小二乘拟合 M2 复振幅  U_s = (2/N) Σ u e^{-iωt}
 2) 该断面跑一次 CELT，得复振幅 U_c(x,z)
 3) 搜索 (x翻转, z翻转) 四种组合，取 |<U_c,U_s>| 最大者定方向
 4) 单一复标定 α = <U_c,U_s>/<U_c,U_c>，残差 R = U_s - αU_c

输出 data/celt_mit_<S>.npz：
  uamp    α|U_c|      线性基线振幅
  mit_amp |U_s|       MIT 真值振幅
  res     |R|         残差振幅
  ratio   幅比中位
  corr    复相关
"""
import os, sys, glob
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from celt_py import celt

MIT = os.path.join(os.path.dirname(PROJ), "mitgcm-slope")
OM = 2 * np.pi / 44712.0
NX, NZ = 83, 200


def mit_complex(d, tmin=0.3):
    u, t = d["u"].astype("f8"), d["t"]
    sel = t >= tmin
    tt = t[sel] * 86400.0
    uu = u[sel] - u[sel].mean(axis=1, keepdims=True)
    U = (uu * np.exp(-1j * OM * tt)[:, None, None]).sum(0) * 2.0 / sel.sum()
    return U


def n2_profile(sec, nz=200):
    T = np.fromfile(os.path.join(MIT, "sec_" + sec, "T.init"), dtype=">f8").reshape(200, NX)
    bathy = np.fromfile(os.path.join(MIT, "sec_" + sec, "bathy.bin"), dtype=">f8")
    dz = (np.abs(bathy).max() + 20.0) / 200
    icol = int(np.argmax(np.abs(bathy)))
    Tcol = T[:, icol]
    N2 = np.zeros(200)
    N2[1:-1] = 9.81 * 1e-3 * (Tcol[:-2] - Tcol[2:]) / (2 * dz)
    N2[0], N2[-1] = N2[1], N2[-2]
    return np.maximum(N2, 1e-8), dz


def run(sec, nz=400, nm=10, b0=0.05):
    dd = np.load(os.path.join(PROJ, "data", "ml", "mitgcm_%s.npz" % sec))
    H, x_km, zz = dd["H"], dd["x_km"], dd["z"][0]
    Us = mit_complex(dd)
    wet = zz >= -H[:, None]
    Us = np.where(wet, Us, 0)

    N2p, dz_mit = n2_profile(sec, nz)
    Hmax = H.max()
    zlev = np.linspace(0, Hmax, nz)                 # 正深度，海表优先
    z_mit = dz_mit * (np.arange(200) + 0.5)
    N2p = np.interp(zlev, z_mit, N2p)

    Hs = H[::-1]
    xm = x_km * 1000.0
    X = 0.5 * (xm[:-1] + xm[1:])
    N2s = np.tile(N2p, (len(Hs), 1))
    A0 = np.zeros(nm, complex); B0 = np.zeros(nm, complex); B0[1] = b0
    u, *_ = celt(Hs, X, A0, B0, N2s, OM, 0.0, 0.01, xm, zlev)
    u = np.asarray(u, dtype=complex)

    # CELT 的 z（nz 层均匀 0..Hmax）插到 MIT 的 200 层深度
    dep_mit = -zz                                  # 正深度 (nx,200)

    def to_mit(field):
        out = np.zeros((field.shape[0], 200), complex)
        for i in range(field.shape[0]):
            out[i] = (np.interp(dep_mit[i], zlev, field[i].real) +
                      1j * np.interp(dep_mit[i], zlev, field[i].imag))
        return out

    best = None
    for fx in (0, 1):
        for fz in (0, 1):
            uc = u[:, ::-1] if fz else u
            uc = to_mit(uc)
            if fx:
                uc = uc[::-1, :]
            num = np.sum(np.conj(uc[wet]) * Us[wet])
            den = np.sqrt(np.sum(np.abs(uc[wet]) ** 2) * np.sum(np.abs(Us[wet]) ** 2))
            sc = abs(num) / (den + 1e-30)
            if best is None or sc > best[0]:
                best = (sc, uc, num, fx, fz)
    corr, Uc, num, fx, fz = best
    alpha = num / (np.sum(np.abs(Uc[wet]) ** 2) + 1e-30)
    Ubase = alpha * Uc
    R = np.where(wet, Us - Ubase, 0)

    uamp = np.where(wet, np.abs(Ubase), np.nan).astype("f4")
    mamp = np.where(wet, np.abs(Us), np.nan).astype("f4")
    res = np.where(wet, np.abs(R), np.nan).astype("f4")
    ratio = float(np.nanmedian(uamp / np.maximum(mamp, 1e-6)))

    np.savez_compressed(os.path.join(PROJ, "data", "celt_mit_%s.npz" % sec),
                        uamp=uamp, mit_amp=mamp, res=res, ratio=ratio, corr=corr,
                        H=H, x_km=x_km, alpha=alpha, flip=(fx, fz))
    print("  %-10s CELT|u|max %.3f  MIT|u|max %.3f  幅比中位 %.2f  复相关 %.3f  残差占比 %.2f  翻转 %d%d"
          % (sec, np.nanmax(uamp), np.nanmax(mamp), ratio, corr,
             np.nanmean(res ** 2) / max(np.nanmean(mamp ** 2), 1e-12), fx, fz))


def main():
    secs = sys.argv[1:] or sorted(
        os.path.basename(p)[7:-4] for p in glob.glob(os.path.join(PROJ, "data", "ml", "mitgcm_*.npz")))
    for s in secs:
        try:
            run(s)
        except Exception as e:
            import traceback; traceback.print_exc()
            print("  %-10s 失败 %s" % (s, e))


if __name__ == "__main__":
    main()