# -*- coding: utf-8 -*-
"""NOAA CO-OPS 多站数据下载。

接口：https://api.tidesandcurrents.noaa.gov/api/prod/datagetter
免费、无需 key，但有三条硬约束必须写在代码里：
  1) 单次请求有时间跨度上限 -> 按年切块（图里「先小后大」，一次拉 15 年会超时）
  2) 返回的是「行式 JSON + 空值'"'字符串"，不是规整的 ndarray -> 必须逐块落盘再拼，
     中途断了能续（resume），不然一次网络抖动全部白拉
  3) 水位字段 v 是实测值，f 是 NOAA 官方质控标记（0 好 / 1 超限 / 2 离群 / 3 缺测 /
     4 变化率异常 / 5 时间不一致）—— f 是我们做异常检测时的「真值标签」，
     千万别在清洗时把 f != 0 的行直接删掉，否则异常检测就没考卷了。

用法：
    python src/noaa_tide.py tide      # 下载逐时水位
    python src/noaa_tide.py met       # 下载气象协变量
"""
from __future__ import annotations

import io
import json
import sys
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import DATA_RAW, MET_PRODUCTS, MET_YEARS, STATIONS, WL_YEARS

API = "https://api.tidesandcurrents.noaa.gov/api/prod/datagetter"
OUT = DATA_RAW / "tide"
OUT.mkdir(parents=True, exist_ok=True)


def fetch(product: str, station: str, d0: str, d1: str, retries: int = 3) -> pd.DataFrame | None:
    """取一个时间块，返回 DataFrame 或 None（该站该要素无数据）。"""
    q = {
        "product": product, "application": "research",
        "begin_date": d0, "end_date": d1,
        "station": station, "time_zone": "gmt", "units": "metric", "format": "json",
    }
    if product in ("hourly_height", "water_level"):
        q["datum"] = "MSL"
    else:
        # 气象要素默认给 6 分钟，一次只允许 31 天；interval=h 才是逐时、可拉整年
        q["interval"] = "h"
    url = f"{API}?{urllib.parse.urlencode(q)}"
    for k in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=90) as r:
                raw = r.read().decode()
            js = json.loads(raw)
        except Exception as e:  # 网络抖动 / 限流
            time.sleep(2 + 3 * k)
            continue
        if "error" in js:
            msg = str(js["error"].get("message", ""))
            if "No data" in msg or "no data" in msg:
                return None
            time.sleep(2 + 3 * k)
            continue
        rows = js.get("data")
        if not rows:
            return None
        df = pd.DataFrame(rows)
        df["t"] = pd.to_datetime(df["t"], utc=True)
        return df
    return None


def download_tide():
    jobs = []
    for sid in STATIONS:
        for y in range(WL_YEARS[0], WL_YEARS[1] + 1):
            jobs.append(("hourly_height", sid, f"{y}0101", f"{y}1231"))
    run(jobs, tag="水位")


def download_met():
    jobs = []
    for prod in MET_PRODUCTS:
        for sid in STATIONS:
            for y in range(MET_YEARS[0], MET_YEARS[1] + 1):
                jobs.append((prod, sid, f"{y}0101", f"{y}1231"))
    run(jobs, tag="气象")


def run(jobs, tag: str, workers: int = 6):
    jobs = [j for j in jobs if not (OUT / f"{j[1]}_{j[0]}_{j[2][:4]}.csv").exists()]
    print(f"[{tag}] 待下载 {len(jobs)} 块")
    ok = fail = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(fetch, *j): j for j in jobs}
        for i, f in enumerate(as_completed(futs), 1):
            prod, sid, d0, _ = futs[f]
            try:
                df = f.result()
            except Exception:
                df = None
            if df is None or df.empty:
                fail += 1
                continue
            # 用 CSV 落盘而不是 parquet：环境里没装 pyarrow 时 to_parquet 会抛异常，
            # 被上面的 except 吞掉，表现为"全程成功、目录全空"。CSV 无依赖，也方便人肉抽查。
            df.to_csv(OUT / f"{sid}_{prod}_{d0[:4]}.csv", index=False)
            ok += 1
            if i % 20 == 0:
                print(f"  {i}/{len(jobs)}  成功{ok} 空{fail}")
    print(f"[{tag}] 完成：成功 {ok}，空 {fail}，目录 {OUT}")


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "tide"
    download_tide() if what == "tide" else download_met()