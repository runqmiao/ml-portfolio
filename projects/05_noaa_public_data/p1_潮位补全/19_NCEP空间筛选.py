# -*- coding: utf-8 -*-
"""P1 第 19 步：空间气象场能不能把「信息不足」补上？（NCEP/NCAR R1 筛选）

背景：3.14 已经把「信息不足」算成一个数——只用本站气压 + 风，线性模型只能解释亚潮余水位的 21%。
结论是"要加的不是更多年份，是新变量类型"。这一步验第一类新变量：**空间场**。

判据（事先钉死，避免看完结果再改口）：
  线性模型对亚潮余水位的测试段 R² 从 0.21 抬到 **0.40 以上**，才值得接进 LSTM；
  抬不到 0.30 就说明这条路在 240 h 尺度上没戏，换外海 SSH / 上游站水位。

数据：NCEP/NCAR Reanalysis 1，6 小时一次，2.5° 网格
  slp          海平面气压
  uwnd.sig995  σ=0.995（约 50 m）纬向风；R1 没有 10 m 风，这是最接近的一档
  vwnd.sig995  同上经向风
风的高度差会让风应力偏大一点，但本步只做线性 R² 筛选，不影响方向性结论。

三组特征：
  本地 L：站上气压 25 h 均值、气压 6 h 变化、u/v 25 h 均值、风速 25 h 均值（与 15 号脚本逐字一致）
  空间 S：±5° 环域平均风/风速/气压、气压梯度 (∂p/∂x, ∂p/∂y)、风应力旋度
  合并 L+S：看增量
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.config import DATA_PROC, STATIONS
from src.tide_pipe import attach_harmonic, build_arrays, load_all

RAW = ROOT / "data" / "raw" / "ncep"
WIN, SMOOTH = 39, 25
RHO, CD = 1.225, 1.3e-3
BOX = 5.0


def lowpass(a, w=SMOOTH):
    v = np.isfinite(a).astype("float64")
    x = np.where(np.isfinite(a), a, 0.0)
    k = np.ones(w)
    num, den = np.convolve(x, k, mode="same"), np.convolve(v, k, mode="same")
    out = np.where(den > w * 0.5, num / np.maximum(den, 1), np.nan)
    out[:w] = np.nan
    out[-w:] = np.nan
    return out


def lagged(a, k):
    out = np.full_like(a, np.nan, dtype="float64")
    out[k:] = a[:-k]
    return out


def fit_r2(X, y, tr, te):
    out = []
    for sl in (tr, te):
        m = np.isfinite(y) & np.all(np.isfinite(X), axis=1)
        keep = np.zeros(len(y), bool)
        keep[sl.start:sl.stop] = True
        m &= keep
        if m.sum() < 2000:
            out.append(np.nan); continue
        A = np.column_stack([np.ones(m.sum()), X[m]])
        yy = y[m]
        beta, *_ = np.linalg.lstsq(A, yy, rcond=None)
        out.append(1 - float(((yy - A @ beta) ** 2).sum())
                   / max(float(((yy - yy.mean()) ** 2).sum()), 1e-12))
    return out


def load_ncep(years=range(2015, 2025)):
    """读 6 小时场，裁到覆盖全部站点的区域。返回 hours(相对 2015-01-01 的小时数) 与各场。"""
    import xarray as xr

    S, U, V, T = [], [], [], []
    for y in years:
        fs = {"slp": RAW / f"slp.{y}.nc",
              "u": RAW / f"uwnd.sig995.{y}.nc",
              "v": RAW / f"vwnd.sig995.{y}.nc"}
        if not all(p.exists() and p.stat().st_size > 1e6 for p in fs.values()):
            print(f"  跳过 {y}：文件不全"); continue
        with xr.open_dataset(fs["slp"], engine="h5netcdf") as ds:
            da = ds["slp"].sel(lon=slice(120, 230), lat=slice(35, -5)).load()
            S.append(da.values.astype("float32")); T.append(da.time.values)
            lat, lon = da.lat.values.astype("float64"), da.lon.values.astype("float64")
        for key, store in (("u", U), ("v", V)):
            with xr.open_dataset(fs[key], engine="h5netcdf") as ds:
                nm = "uwnd" if key == "u" else "vwnd"
                store.append(ds[nm].sel(lon=slice(120, 230), lat=slice(35, -5))
                             .load().values.astype("float32"))
        print(f"  读入 {y}", flush=True)

    S, U, V = np.concatenate(S), np.concatenate(U), np.concatenate(V)
    t = np.concatenate(T).astype("datetime64[h]")
    hours = ((t - np.datetime64("2015-01-01T00", "h")) / np.timedelta64(1, "h")).astype("int64")
    return hours, S, U, V, lat, lon


def derived(S, U, V, lat):
    """在 2.5° 网格上算风应力、旋度、气压梯度。lat 为降序。"""
    spd = np.hypot(U, V)
    tx, ty = RHO * CD * spd * U, RHO * CD * spd * V
    dlat = 2.5 * 111.0e3
    dlon = (2.5 * 111.0e3 * np.cos(np.deg2rad(lat)))[None, :, None]   # (1,lat,1)
    dtx_dy = np.gradient(tx, axis=1) / (-dlat)      # 索引向南增，故取负得北向梯度
    dty_dx = np.gradient(ty, axis=2) / dlon
    return {
        "slp": S.astype("float64"),
        "u": U.astype("float64"), "v": V.astype("float64"),
        "spd": spd.astype("float64"),
        "curl": (dty_dx - dtx_dy),
        "dpdx": np.gradient(S, axis=2) / dlon,
        "dpdy": -np.gradient(S, axis=1) / dlat,
    }


def station_series(F, lat, lon, sla, slo, hours, n_hours):
    """站上点值 + ±BOX 环域均值（6 小时）→ 线性插值到逐小时。"""
    slo = float(slo) % 360.0          # 西经站（夏威夷）统一到 0–360 网格
    i = int(np.argmin(np.abs(lat - sla)))
    j = int(np.argmin(np.abs(((np.asarray(lon) - slo) + 180) % 360 - 180)))
    m_lat = np.abs(lat - sla) <= BOX
    m_lon = np.abs(lon - slo) <= BOX
    grid = np.arange(n_hours)
    out = {}
    for k, a in F.items():
        pt = a[:, i, j]
        bx = np.nanmean(a[:, m_lat][:, :, m_lon], axis=(1, 2))
        out[f"{k}_pt"] = np.interp(grid, hours, pt)
        out[f"{k}_box"] = np.interp(grid, hours, bx)
    return out


def main():
    d = load_all()
    d = attach_harmonic(d)
    b = build_arrays(d)
    tr, va, te = d["split"]
    raw, harm, obs = b["raw"], d["harm"], d["obs"]
    n = raw.shape[0]

    print("读 NCEP ...")
    hours, S, U, V, lat, lon = load_ncep()
    F = derived(S, U, V, lat)
    print(f"  网格 {len(lat)}×{len(lon)}（{lat[0]:.0f}→{lat[-1]:.0f}°N，{lon[0]:.0f}→{lon[-1]:.0f}°E），"
          f"{len(hours)} 个 6 小时时次")

    rows = []
    for i, sid in enumerate(d["sids"]):
        name, sla, slo = STATIONS[sid]
        r = np.where(obs[:, i], raw[:, i] - harm[:, i], np.nan)
        rs = lowpass(r, WIN)

        p = lowpass(b["cov"]["pres"][:, i].astype("float64"), SMOOTH)
        L = np.column_stack([p, p - lagged(p, 6),
                             lowpass(b["cov"]["wu"][:, i].astype("float64"), SMOOTH),
                             lowpass(b["cov"]["wv"][:, i].astype("float64"), SMOOTH),
                             lowpass(np.hypot(b["cov"]["wu"][:, i], b["cov"]["wv"][:, i]).astype("float64"), SMOOTH)])

        G = station_series(F, lat, lon, sla, slo, hours, n)
        pb = lowpass(G["slp_box"])
        Sp = np.column_stack([
            pb, pb - lagged(pb, 6),
            lowpass(G["u_box"]), lowpass(G["v_box"]), lowpass(G["spd_box"]),
            lowpass(G["dpdx_box"]) * 1e4, lowpass(G["dpdy_box"]) * 1e4,
            lowpass(G["curl_box"]) * 1e7,
        ])

        r2_L = fit_r2(L, rs, tr, te)[1]
        r2_S = fit_r2(Sp, rs, tr, te)[1]
        r2_LS = fit_r2(np.column_stack([L, Sp]), rs, tr, te)[1]
        # 分组消融：风环域 / 气压环域 / 梯度与旋度，各自加在本地之上
        grp = {"风环域": [2, 3, 4], "气压环域": [0, 1], "梯度+旋度": [5, 6, 7]}
        sub = {k: fit_r2(np.column_stack([L, Sp[:, c]]), rs, tr, te)[1] for k, c in grp.items()}
        rows.append({"站": name, "R2_本地": r2_L, "R2_空间": r2_S,
                     "R2_本地+空间": r2_LS, "增量": r2_LS - r2_L,
                     "+风环域": sub["风环域"], "+气压环域": sub["气压环域"],
                     "+梯度旋度": sub["梯度+旋度"]})
        print(f"  {name:12s} 本地 {r2_L:.3f} | 空间 {r2_S:.3f} | 合并 {r2_LS:.3f}"
              f"（{r2_LS - r2_L:+.3f}）", flush=True)

    df = pd.DataFrame(rows).round(3)
    avg = {"站": "平均", "R2_本地": df["R2_本地"].mean(), "R2_空间": df["R2_空间"].mean(),
           "R2_本地+空间": df["R2_本地+空间"].mean(), "增量": df["增量"].mean(),
           "+风环域": df["+风环域"].mean(), "+气压环域": df["+气压环域"].mean(),
           "+梯度旋度": df["+梯度旋度"].mean()}
    df = pd.concat([df, pd.DataFrame([avg])], ignore_index=True).round(3)
    df.to_csv(DATA_PROC / "p1_NCEP空间筛选.csv", index=False, encoding="utf-8-sig")

    print("\n【空间场能不能补上信息】")
    print(df.to_string(index=False))
    print(f"\n判据：≥0.40 才接进模型；当前合并 R² = {avg['R2_本地+空间']:.3f}")


if __name__ == "__main__":
    main()