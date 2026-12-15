# -*- coding: utf-8 -*-
"""174_mooring_inventory.py —— 锚系盘点 + 断面/锚系位置图。

为什么先做这个
--------------
实测对比要先把「手上有什么」摆清楚，否则容易拿不可比的量去比：
ADCP 只测上层（14–246 m），而 TJA1 断面水深 560–2750 m；
浮标是漂的（Location 文件显示经度跨 110.4–116.0），所以「锚系位置」只能取活动中心。

产出
----
1. 表：每个 ADCP 的站点、时间跨度、深度层、经纬度活动范围 → results/mooring_inventory.csv
2. 图：南海地形 + TJA1 断面 + 5 个浮标位置 + 各站 ADCP 深度覆盖 → results/mooring_map.png

与旧代码隔离：只新建文件，不覆盖任何已有结果。
"""
import os, glob, csv
import numpy as np
import xarray as xr
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as _fm
for _p in ['/System/Library/Fonts/PingFang.ttc']:
    try: _fm.fontManager.addfont(_p)
    except Exception: pass
plt.rcParams['font.sans-serif'] = ['PingFang SC', 'Arial Unicode MS', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

HERE = os.path.dirname(os.path.abspath(__file__)); PROJ = os.path.dirname(HERE)
RAW = os.path.join(PROJ, "data", "real", "scs_public", "mooring_raw",
                   "Moored Observation in Northern South China Sea during 2014-2016", "2014-2015")
ADCP_DIR = os.path.join(RAW, "Ocean", "Current", "ADCP")
LOC_DIR = os.path.join(RAW, "Location")
RES = os.path.join(PROJ, "results")


DAY_2014 = 735599.0   # 前推格里高利日历下 2014-01-01 的日序号（0000-01-01 记 0）


def to_date(t):
    """数据写着 days since 0000-01-01，但 cftime 会解成 2015（差一年）。
    metadata.txt 明确起始 2014-06-05，故用固定基准 2014-01-01=735599 手工换算。"""
    import datetime as dt
    return (dt.datetime(2014, 1, 1) + dt.timedelta(days=float(t[0]) - DAY_2014)).strftime("%Y-%m-%d")


def loc_of(tag):
    """取该浮标所有 Location 文件的经纬度中位数作活动中心。"""
    # Location 有两种坑：带 nan；且早期段经度跑到 110°E（不是固定锚系该有的范围）。
    # 取最后一段（Location-3，布放稳定后）并只用有限值。
    fs = sorted(glob.glob(os.path.join(LOC_DIR, "*_%s.nc" % tag)))
    if not fs:
        return np.nan, np.nan, np.nan, np.nan
    ds = xr.open_dataset(fs[-1])
    lo = ds["longitude"].values; la = ds["latitude"].values
    lo, la = lo[np.isfinite(lo)], la[np.isfinite(la)]
    ds.close()
    if len(lo) == 0:
        return np.nan, np.nan, np.nan, np.nan
    return float(np.median(lo)), float(np.median(la)), float(lo.min()), float(lo.max())


def main():
    rows = []
    print("%-16s %-10s %-10s %6s %10s %10s" % ("文件", "起始", "结束", "层数", "深度范围", "中心位置"))
    for f in sorted(glob.glob(os.path.join(ADCP_DIR, "*.nc"))):
        ds = xr.open_dataset(f)
        tag = os.path.basename(f).replace(".nc", "")
        buoy = tag.split("_")[-1]
        t = ds["time"].values
        bins = ds["bin"].values
        d0 = float(ds["depth0"]) if "depth0" in ds else 0.0
        lon, lat, lo_min, lo_max = loc_of(buoy)
        row = dict(file=os.path.basename(f), buoy=buoy,
                   t_start=to_date(t[:1]), t_end=to_date(t[-1:]),
                   n_time=len(t), dt_min=float(np.median(np.diff(t)) * 24 * 60),
                   n_bin=len(bins), z_min=float(bins.min()) + d0, z_max=float(bins.max()) + d0,
                   depth0=d0, lon=lon, lat=lat, lon_span=lo_max - lo_min)
        rows.append(row)
        print("%-16s %-10s %-10s %6d %5.0f–%-5.0f %8.3fE %7.3fN"
              % (os.path.basename(f), row["t_start"], row["t_end"], row["n_bin"],
                 row["z_min"], row["z_max"], lon, lat))
        ds.close()

    os.makedirs(RES, exist_ok=True)
    with open(os.path.join(RES, "mooring_inventory.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    print("\n已写 results/mooring_inventory.csv")

    # ---------------- 图 ----------------
    b = np.load(os.path.join(PROJ, "data", "real", "scs_public", "bathy_scs_005.npz"))
    lon_g, lat_g, H = b["lon"], b["lat"], b["H"]

    # TJA1 断面端点（x=0 深端 → x=250 km 浅端）
    tja = dict(lon=[118.267, 116.0], lat=[19.769, 20.5])
    s = np.load(os.path.join(PROJ, "data", "ml", "schism_2dv_tja1.npz"))
    xkm, Ht = s["x_km"], s["H"]

    fig = plt.figure(figsize=(15.5, 6.2))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.45, 1], wspace=.22)

    ax = fig.add_subplot(gs[0])
    dep = -H                                  # H 是海底高程（负=海洋），水深取反
    dep_plot = np.where(dep > 50, dep, np.nan)  # 只留海洋（浅于 50 m 视为陆地）
    pc = ax.pcolormesh(lon_g, lat_g, dep_plot, cmap="Blues", vmin=0, vmax=4000,
                       shading="auto")
    ax.contour(lon_g, lat_g, dep_plot, levels=[500, 1000, 2000, 3000], colors="0.45",
               linewidths=.7, linestyles=":")
    cb = plt.colorbar(pc, ax=ax, fraction=.04, pad=.02); cb.set_label("水深 (m)")

    ax.plot(tja["lon"], tja["lat"], "r-", lw=3, label="TJA1 断面 (2DV)", zorder=5)
    ax.plot(tja["lon"][0], tja["lat"][0], "rv", ms=10, mfc="red", zorder=6)
    ax.plot(tja["lon"][1], tja["lat"][1], "r^", ms=10, mfc="none", mec="red", zorder=6)
    ax.text(tja["lon"][0] + .15, tja["lat"][0] - .38, "深端 2750 m", color="r", fontsize=9)
    ax.text(tja["lon"][1] - .95, tja["lat"][1] + .22, "浅端 560 m", color="r", fontsize=9)

    seen = {}
    for r in rows:
        if np.isnan(r["lon"]):
            continue
        key = r["buoy"]
        seen.setdefault(key, []).append(r)
    cols = {"Buoy1": "tab:orange", "Buoy2": "tab:green", "Buoy3": "tab:purple",
            "Buoy4": "tab:brown", "Buoy5": "tab:blue"}
    for buoy, rs in seen.items():
        key = rs[0]["buoy"]
        c = cols.get(key, "k")
        ax.plot(rs[0]["lon"], rs[0]["lat"], "o", ms=9, mfc=c, mec="k", mew=.8, zorder=7)
        ax.text(rs[0]["lon"] + .18, rs[0]["lat"] + .12, key, fontsize=9.5, color=c,
                fontweight="bold", zorder=8)
    # 最近的锚系到断面端点连线
    b1 = [r for r in rows if r["buoy"] == "Buoy1"]
    if b1 and not np.isnan(b1[0]["lon"]):
        ax.annotate("", xy=(tja["lon"][1], tja["lat"][1]),
                    xytext=(b1[0]["lon"], b1[0]["lat"]),
                    arrowprops=dict(arrowstyle="<->", color="0.35", lw=1.1, ls="--"))
        ax.text((tja["lon"][1] + b1[0]["lon"]) / 2, (tja["lat"][1] + b1[0]["lat"]) / 2 - .22,
                "88 km", fontsize=8.5, color="0.3")

    ax.set_xlim(108.5, 121); ax.set_ylim(14, 23)
    ax.set_xlabel("经度 (°E)"); ax.set_ylabel("纬度 (°N)")
    ax.set_title("南海北部：TJA1 断面与实测锚系（2014–2015）")
    ax.legend(loc="lower left", fontsize=9); ax.grid(alpha=.25)

    ax = fig.add_subplot(gs[1])
    n = len(rows)
    for i, r in enumerate(rows):
        ax.add_patch(plt.Rectangle((.10, i - .30), .80, .60,
                                   fc="tab:orange", ec="k", alpha=.55, lw=.6))
        ax.text(.50, i, "%d–%d m" % (r["z_min"], r["z_max"]),
                ha="center", va="center", fontsize=9)
    fig.text(.775, .015, "注：TJA1 断面水深 560–2750 m，ADCP 最深只到 848 m，下半断面无实测可比",
             ha="center", fontsize=8.5, color="tab:red")
    labs = ["%s · %s" % (r["buoy"], r["file"].split("_")[0]) for r in rows]
    ax.set_yticks(range(n)); ax.set_yticklabels(labs, fontsize=8.5)
    ax.set_ylim(n - .3, -.7)
    ax.set_xlim(0, 1); ax.set_xticks([])
    ax.set_title("ADCP 垂向覆盖 vs 断面水深")

    plt.suptitle("实测数据家底盘点", fontsize=12.5, y=.99)
    o = os.path.join(RES, "mooring_map.png")
    plt.savefig(o, dpi=140, bbox_inches="tight")
    print("已写", o)


if __name__ == "__main__":
    main()
