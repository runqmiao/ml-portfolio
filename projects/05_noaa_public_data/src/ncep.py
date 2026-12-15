# -*- coding: utf-8 -*-
"""NCEP/NCAR R1 空间场 → 逐站逐小时特征（带缓存）。

为什么单独成模块：训练脚本每跑一个配置都要加载一次数据，
如果每次都去读 30 个 NetCDF（约 700 MB、几十秒），一轮扫描下来时间全耗在 IO 上。
这里把结果固化成一个 npz（约 17 MB），后续直接从磁盘 memmap。

特征（6 个，全部是「站周围 ±5° 环域」的量，不是站上单点）：
    u_box / v_box / spd_box   环域平均风与其模
    dpdx  / dpdy              环域气压的东西/南北梯度
    curl                      风应力旋度
依据是 19 号脚本的分组消融：这三组各自都有增量且互相补充。

注意：R1 没有 10 m 风，用的是 σ=0.995（约 50 m）的风，风应力会偏大；
本模块只把它当作"大尺度环流指数"用，不参与任何量纲物理换算。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.config import DATA_PROC, STATIONS

RAW = ROOT / "data" / "raw" / "ncep"
CACHE = DATA_PROC / "p1_ncep_feats.npz"
NAMES = ["u_box", "v_box", "spd_box", "dpdx", "dpdy", "curl"]
RHO, CD, BOX = 1.225, 1.3e-3, 5.0


def _load_year(y: int):
    import xarray as xr
    fs = {"slp": RAW / f"slp.{y}.nc",
          "u": RAW / f"uwnd.sig995.{y}.nc",
          "v": RAW / f"vwnd.sig995.{y}.nc"}
    if not all(p.exists() and p.stat().st_size > 1e6 for p in fs.values()):
        raise FileNotFoundError(f"{y} 缺文件")
    with xr.open_dataset(fs["slp"], engine="h5netcdf") as ds:
        da = ds["slp"].sel(lon=slice(120, 230), lat=slice(35, -5)).load()
        S, t = da.values.astype("float64"), da.time.values
        lat, lon = da.lat.values.astype("float64"), da.lon.values.astype("float64")
    with xr.open_dataset(fs["u"], engine="h5netcdf") as ds:
        U = ds["uwnd"].sel(lon=slice(120, 230), lat=slice(35, -5)).load().values.astype("float64")
    with xr.open_dataset(fs["v"], engine="h5netcdf") as ds:
        V = ds["vwnd"].sel(lon=slice(120, 230), lat=slice(35, -5)).load().values.astype("float64")
    return S, U, V, t, lat, lon


def _fields(S, U, V, lat):
    spd = np.hypot(U, V)
    tx, ty = RHO * CD * spd * U, RHO * CD * spd * V
    dlat = 2.5 * 111.0e3
    dlon = (2.5 * 111.0e3 * np.cos(np.deg2rad(lat)))[None, :, None]
    curl = np.gradient(ty, axis=2) / dlon - np.gradient(tx, axis=1) / (-dlat)
    return dict(u=U, v=V, spd=spd,
                dpdx=np.gradient(S, axis=2) / dlon,
                dpdy=-np.gradient(S, axis=1) / dlat,
                curl=curl)


def build(years=range(2015, 2025), n_hours: int = 87672, force: bool = False):
    """返回 (T, S, K) 逐小时特征与 channel 名。有缓存直接读。"""
    if CACHE.exists() and not force:
        z = np.load(CACHE)
        arr = z["arr"]
        if arr.shape[0] == n_hours:
            print(f"  NCEP 特征缓存命中：{arr.shape} {CACHE.name}")
            return arr, list(z["names"])
        print("  缓存长度不匹配，重建")

    sids = list(STATIONS)
    S_list, T_list = [], []
    for y in years:
        Ss, U, V, t, lat, lon = _load_year(y)
        F = _fields(Ss, U, V, lat)
        # 先按站抽成 6 条 6 小时序列（区域很小，这一步不走网络）
        per = []
        for sid in sids:
            name, sla, slo = STATIONS[sid]
            slo = float(slo) % 360.0
            m_lat = np.abs(lat - sla) <= BOX
            m_lon = np.abs(lon - slo) <= BOX
            per.append(np.stack([np.nanmean(F[k.replace('_box', '')][:, m_lat][:, :, m_lon],
                                     axis=(1, 2)) for k in NAMES], axis=1))
        S_list.append(np.stack(per, axis=1))          # (t, S, K)
        T_list.append(t.astype("datetime64[h]"))
        print(f"  读入 {y}", flush=True)

    arr6 = np.concatenate(S_list)                     # 6 小时
    t = np.concatenate(T_list)
    hours = ((t - np.datetime64("2015-01-01T00", "h")) / np.timedelta64(1, "h")).astype("int64")

    grid = np.arange(n_hours)
    out = np.empty((n_hours, arr6.shape[1], arr6.shape[2]), dtype="float32")
    for s in range(arr6.shape[1]):
        for k in range(arr6.shape[2]):
            out[:, s, k] = np.interp(grid, hours, arr6[:, s, k])
    np.savez_compressed(CACHE, arr=out, names=np.array(NAMES))
    print(f"  已缓存 {CACHE.name}  {out.shape}")
    return out, NAMES


if __name__ == "__main__":
    a, n = build(force=True)
    print(a.shape, n)
    print("范围检查（每通道 1%/99% 分位）：")
    for k, nm in enumerate(n):
        lo, hi = np.percentile(a[:, :, k], [1, 99])
        print(f"  {nm:8s} {lo:12.4f} ~ {hi:12.4f}")