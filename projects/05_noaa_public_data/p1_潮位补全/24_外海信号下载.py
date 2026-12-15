# -*- coding: utf-8 -*-
"""P1 第 24 步：给关岛找"外海信号"（3.19）。

3.18 的结论是：NCEP 局地气象场再怎么补，关岛两站的亚潮 R² 只有 0.165——
缺的不是"更准的局地天气"，而是**大尺度海面高度信号**。关岛在赤道西太平洋，
ENSO 期间整个暖池的海面高度会整体升降 20–30 cm（西太是 ENSO 的海平面"放大器"），
这个信号局地气压风根本推不出来。

数据源：仍然只用 CO-OPS（同一个 API、同一套质控），但换成**离关岛 2000 km 以上**的岛：
  * 1820000 Kwajalein（马绍尔群岛，8.7°N 167.7°E，赤道西太，ENSO 信号最强）
  * 1890000 Wake Island（19.3°N 166.6°E，北太西侧）
加上 ONI（NOAA CPC 的 Oceanic Niño Index，月分辨率，纯文本），作为"慢状态"标量。

为什么不用卫星高度计：CMEMS / PO.DAAC 都要注册账号，Aviso 无公开直链；
本项目从第一张图起就守着"真能下载、别人能复现"这条线，所以退一步用**岛站水位**
当大尺度海平面代理，并在文档里写清这是代理、不是 SSH。

用法：
    python p1_潮位补全/24_外海信号下载.py
"""
from __future__ import annotations

import sys
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.config import DATA_PROC, DATA_RAW
from src.noaa_tide import OUT, fetch

# 只当下游信号用，不进 STATIONS（否则会被当成第 9、10 个"待补全站"混进考卷）
DONORS = {
    "1820000": ("Kwajalein", 8.7317, 167.7361),
    "1890000": ("Wake", 19.2906, 166.6175),
}
YEARS = range(2015, 2025)
ONI_URL = "https://www.cpc.ncep.noaa.gov/data/indices/oni.ascii.txt"


def download_donors():
    for sid in DONORS:
        for y in YEARS:
            f = OUT / f"{sid}_hourly_height_{y}.csv"
            if f.exists():
                continue
            df = fetch("hourly_height", sid, f"{y}0101", f"{y}1231")
            if df is None or df.empty:
                print(f"  {sid} {y} 无数据")
                continue
            df.to_csv(f, index=False)
        n = len(list(OUT.glob(f"{sid}_hourly_height_*.csv")))
        print(f"  {DONORS[sid][0]:10s} {n}/10 年")


def download_oni():
    f = DATA_RAW / "oni.txt"
    if not f.exists():
        urllib.request.urlretrieve(ONI_URL, f)
    t = pd.read_csv(f, sep=r"\s+")
    print(f"  ONI {t.shape} 列 {list(t.columns)}  {t.iloc[0,0]}–{t.iloc[-1,0]}")
    return t


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    download_donors()
    download_oni()

    # 拼成与 panel 同轴的小表，先看一眼覆盖率（坑 40：下载完整性必须自己校验）
    idx = pd.date_range("2015-01-01", "2024-12-31 23:00", freq="h", tz="UTC")
    cols = {}
    for sid, (name, *_rest) in DONORS.items():
        parts = []
        for y in YEARS:
            f = OUT / f"{sid}_hourly_height_{y}.csv"
            if f.exists():
                d = pd.read_csv(f)
                d["t"] = pd.to_datetime(d["t"], utc=True)
                parts.append(d[["t", "v"]])
        if not parts:
            continue
        s = pd.concat(parts).drop_duplicates("t").set_index("t")["v"]
        s = pd.to_numeric(s, errors="coerce").reindex(idx)
        cols[name] = s
        print(f"  {name:10s} 覆盖 {s.notna().mean():.1%}  最长连续缺 {int(s.isna().astype(int).groupby((s.notna()).cumsum()).sum().max())} h")
    if not cols:
        raise SystemExit("没有下到任何 donor 站数据")
    df = pd.DataFrame(cols)
    df.to_pickle(DATA_PROC / "p1_donor_wl.pkl")
    print("已存", DATA_PROC / "p1_donor_wl.pkl", df.shape)


if __name__ == "__main__":
    main()