# -*- coding: utf-8 -*-
"""OISST v2.1 逐日海温下载 + 裁剪。

三个必须处理的现实（对应图里「空间域」那两条坑位）：
  1) 全球单日文件约 1.7 MB，1981 至今全下是几百 GB —— 只取目标海域 + 目标年份。
  2) 原始网格 lat 是递减的、lon 是 0~360。直接 imshow 会得到南北/东西翻转的图，
     模型也会因为"经度 359° 和 1° 相邻但不连续"而学错 —— 必须重排成递增、-180~180。
  3) 陆地是 NaN。不能当 0 喂给网络，否则模型会把"陆地"当成一种极冷的海温去拟合。

用法：
    python src/oisst.py download    # 下载（断点续传，跳过已存在）
    python src/oisst.py build       # 裁剪 + 堆叠成 npz
"""
from __future__ import annotations

import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, timedelta
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import BBOX, DATA_PROC, DATA_RAW, OISST_URL, OISST_YEARS

RAW = DATA_RAW / "oisst"
RAW.mkdir(parents=True, exist_ok=True)


def dates(y0: int, y1: int):
    d = date(y0, 1, 1)
    while d.year <= y1:
        yield d
        d += timedelta(days=1)


def _one(d: date) -> tuple[str, bool]:
    f = RAW / f"{d:%Y%m%d}.nc"
    if f.exists() and f.stat().st_size > 500_000:
        return f.name, True
    url = OISST_URL.format(ym=f"{d:%Y%m}", ymd=f"{d:%Y%m%d}")
    for k in range(3):
        try:
            with urllib.request.urlopen(url, timeout=120) as r, open(f, "wb") as w:
                w.write(r.read())
            if f.stat().st_size > 500_000:
                return f.name, True
        except Exception:
            time.sleep(1 + 2 * k)
    if f.exists():
        f.unlink()
    return f.name, False


def download(workers: int = 8):
    ds = list(dates(*OISST_YEARS))
    print(f"目标 {len(ds)} 天 -> {RAW}")
    ok = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_one, d) for d in ds]
        for i, f in enumerate(as_completed(futs), 1):
            if f.result()[1]:
                ok += 1
            if i % 50 == 0:
                print(f"  {i}/{len(ds)} 完成，成功 {ok}")
    print(f"下载结束：成功 {ok}/{len(ds)}")


def build():
    """把所有单日文件裁到 BBOX，重排成 lat 递增 / lon -180~180，堆成 (T,H,W)。"""
    import xarray as xr

    files = sorted(RAW.glob("*.nc"))
    if not files:
        raise SystemExit("没有原始文件，先跑 download")
    lon0, lon1 = BBOX["lon"]
    lat0, lat1 = BBOX["lat"]

    sst, times, lat, lon = [], [], None, None
    bad = 0
    for f in files:
        try:
            with xr.open_dataset(f, engine="h5netcdf") as ds:
                v = ds["sst"].isel(zlev=0, time=0)
                # 经度 0~360 -> -180~180，先把负经度搬回正区间再裁
                v = v.assign_coords(lon=((v.lon + 180) % 360) - 180).sortby("lon")
                # lat 递减 -> 递增
                v = v.sortby("lat")
                sub = v.sel(lon=slice(lon0, lon1), lat=slice(lat0, lat1))
                if lat is None:
                    lat, lon = sub.lat.values, sub.lon.values
                sst.append(sub.values.astype("float32"))
                times.append(np.datetime64(f.stem, "D"))
        except Exception:
            bad += 1          # 正在下载/损坏的文件直接跳过，不要因为一个文件毁掉整批
            continue
    if bad:
        print(f"跳过 {bad} 个无法读取的文件（可能在下载中）")

    arr = np.stack(sst)                       # (T,H,W)
    # OISST 用 -9 之类的大负数标缺测，统一换成 NaN
    arr[arr <= -100] = np.nan
    lat, lon = np.asarray(lat, "float32"), np.asarray(lon, "float32")
    ocean = ~np.isnan(arr).all(axis=0)        # 只要某天有值就算海洋格点
    print(f"堆叠完成 {arr.shape}  海洋格点 {ocean.sum()}/{ocean.size}  "
          f"缺测率 {np.isnan(arr[:, ocean]).mean():.3%}")
    np.savez_compressed(DATA_PROC / "sst_scs.npz", sst=arr, lat=lat, lon=lon,
                        time=np.array(times, dtype="datetime64[D]"), ocean=ocean)
    print(f"已写 {DATA_PROC/'sst_scs.npz'}")


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "download"
    download() if what == "download" else build()