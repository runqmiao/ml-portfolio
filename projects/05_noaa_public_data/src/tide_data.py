# -*- coding: utf-8 -*-
"""把 CO-OPS 的零散 parquet 拼成一张规整的 (时间 × 站点 × 变量) 表。

这一步解决的是图里最容易被忽略、但一错就白训的两件事：
  * 时间是「不连续」的：站点会停机、会跳小时。必须先建立一条完整的小时轴再 reindex，
    否则 np.roll / 差分 / 滑窗全都在跨缺口取值，模型学到的是幻觉。
  * 缺测有两种写法：NOAA 返回空字符串 "" 和 质控标记 f != 0。前者是"没数据"，
    后者是"有数据但被官方判为可疑"。混在一起会毁掉异常检测的标签。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import DATA_RAW, STATIONS

TIDE_DIR = DATA_RAW / "tide"


def _worst_flag(s: pd.Series) -> pd.Series:
    """'0,2' -> 2；空 -> 3（视为缺测）"""
    def f(x):
        if not isinstance(x, str):
            return 3
        vals = [int(c) for c in x.split(",") if c.strip().isdigit()]
        return max(vals) if vals else 3
    return s.map(f).astype("int8")


def _one_station(sid: str) -> pd.DataFrame:
    parts = sorted(TIDE_DIR.glob(f"{sid}_*.csv"))
    if not parts:
        return pd.DataFrame()
    by_prod = {}
    for p in parts:
        # 文件名形如 1611400_hourly_height_2010.csv，product 名本身含下划线，
        # 不能用 split("_")[1] 取（那会得到 "hourly"），得掐掉站号和年份
        prod = p.stem[len(sid) + 1:-5]
        df = pd.read_csv(p)
        df["t"] = pd.to_datetime(df["t"], utc=True)
        df = df.drop_duplicates("t").set_index("t")
        if prod in ("hourly_height", "water_level"):
            out = pd.DataFrame({"wl": pd.to_numeric(df["v"], errors="coerce")})
            out["wl_flag"] = _worst_flag(df["f"])
        elif prod == "air_pressure":
            out = pd.DataFrame({"pres": pd.to_numeric(df["v"], errors="coerce")})
            out["pres_flag"] = _worst_flag(df["f"])
        elif prod == "wind":
            out = pd.DataFrame({
                "wspd": pd.to_numeric(df.get("s"), errors="coerce"),
                "wdir": pd.to_numeric(df.get("d"), errors="coerce"),
                "wgust": pd.to_numeric(df.get("g"), errors="coerce"),
            })
            out["wind_flag"] = _worst_flag(df["f"])
        elif prod == "air_temperature":
            out = pd.DataFrame({"atmp": pd.to_numeric(df["v"], errors="coerce")})
            out["atmp_flag"] = _worst_flag(df["f"])
        else:
            continue
        # 同一个变量在不同年份的 CSV 必须 **沿时间轴(row) 拼**。
        # 如果一年一列地横向拼，会得到 15 个都叫 "wl" 的列，各年数据互相错开，
        # 选中第一列时"只有 2010 年有值"——表面上像 90% 缺测，其实是自己拼错了。
        by_prod.setdefault(prod, []).append(out)
    frames = [pd.concat(v, axis=0).sort_index() for v in by_prod.values()]
    if not frames:
        return pd.DataFrame()
    m = pd.concat(frames, axis=1)
    m = m[~m.index.duplicated(keep="first")].sort_index()
    m.columns = pd.MultiIndex.from_product([[sid], m.columns])
    return m


def build_panel(start="2015-01-01", end="2024-12-31 23:00") -> pd.DataFrame:
    """返回 index=UTC 小时，columns=(站号, 变量) 的宽表。"""
    ms = [_one_station(s) for s in STATIONS]
    ms = [m for m in ms if not m.empty]
    panel = pd.concat(ms, axis=1)
    idx = pd.date_range(start, end, freq="h", tz="UTC")
    panel = panel.reindex(idx)
    panel.index.name = "time"
    return panel


def tidy(panel: pd.DataFrame):
    """拆成 (水位, 水位质控, 协变量) 三块 ndarray，方便直接喂模型。"""
    sids = [s for s in STATIONS if (s, "wl") in panel.columns]
    wl = panel[[(s, "wl") for s in sids]].to_numpy("float32")
    flag = panel[[(s, "wl_flag") for s in sids]].fillna(3).to_numpy("int8")
    cov = {}
    for v in ("pres", "wspd", "atmp"):
        cols = [(s, v) for s in sids if (s, v) in panel.columns]
        if len(cols) == len(sids):
            cov[v] = panel[cols].to_numpy("float32")
    # 风速拆成东西/南北分量，比直接给"速度+方向"更好学（方向 0/360 断点在网络里是灾难）
    if "wspd" in cov:
        dirs = panel[[(s, "wdir") for s in sids]].to_numpy("float32")
        rad = np.deg2rad(dirs)
        cov["wu"] = cov["wspd"] * np.sin(rad)
        cov["wv"] = cov["wspd"] * np.cos(rad)
        del cov["wspd"]
    # 质控标记 >=2 视为官方判定的可疑值：保留数值（后面当异常检测的真值），
    # 但训练补全模型时要当作"不可信"遮掉
    bad = flag >= 2
    return sids, wl, flag, bad, cov


if __name__ == "__main__":
    p = build_panel()
    p.to_pickle(DATA_RAW / "panel.pkl")
    sids, wl, flag, bad, cov = tidy(p)
    print("站点", [STATIONS[s][0] for s in sids])
    print("时间", p.index[0], "->", p.index[-1], "共", len(p), "小时")
    for i, s in enumerate(sids):
        n = np.isnan(wl[:, i]).sum()
        print(f"  {STATIONS[s][0]:12s} 缺测 {n:6d} ({n/len(wl):6.2%})  "
              f"官方标可疑 {int(bad[:, i].sum()):5d}")
    print("协变量", {k: v.shape for k, v in cov.items()})