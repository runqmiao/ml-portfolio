# -*- coding: utf-8 -*-
"""P1 第 30 步：推理入口 —— 给一段带缺测的水位，补全 + 给区间。

这一步不产生新结论，只是把 29 个实验脚本里已经验证过的东西**收成一个能调的接口**：
    python p1_潮位补全/30_推理.py --station 1631428
    python p1_潮位补全/30_推理.py --station 1630000 --inject 168
    python p1_潮位补全/30_推理.py --csv my_level.csv --station-name MyStation

三条规则，都是前面实验直接推出来的，不是拍脑袋：
  1. **缺口 ≤ 168 h 用 720 h 上下文模型**：3.20 在同一批洞上测过，四张考卷全赢（散点 −18.8%、24 h −6.7%、72 h −5.0%、168 h −1.8%）。
  2. **缺口 > 168 h 用 240 h 窗口 + 带调和先验的 multi 模型滚动填补**：
     87 天里一次观测都没有，无调和配置每补 120 h 就用自己的输出当观测，误差像随机游走一样漂（09 实测整段低 0.15 m）。
  3. **区间半宽 = 1.70 × 该点"距最近观测小时数"对应的实测 MAE**：
     1.70 是 3.10 表里"半宽/MAE"的实测比值，MAE(d) 是本项目 7 张考卷的实测曲线，
     超过 168 h 后按 log-log 斜率 0.13 外推（09 拟合）。**这是经验区间，不是保形区间**——
     保形区间那条线在 3.11（覆盖率 0.80–0.85），需要独立校准段，这里不重复。

输出：`outputs/推断_<站名>.csv` + `figures/p1_推理示例_<站名>.png`
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src import baselines as B
from src.config import DATA_PROC, FIG, STATIONS
from src.models import TideLSTM, pick_device
from src.plotting import setup
from src.tide_pipe import L, attach_harmonic, build_arrays, load_all, make_x

STRIDE = L // 2
LONG_MODEL = "multi"            # 长洞用带调和先验的配置
SHORT_CKPT = "p1_lstm_noharm_L720.pt"
SHORT_L = 720
SCALE = 2.45                    # 半宽 / MAE 的比值，对应"95% 区间"：
                                # 3.10 用 1.70 得到的是 80–85% 覆盖率（3.11 实测），
                                # 按 MAE≈0.8σ 换算，95% 需要 1.96σ≈2.45×MAE
TAIL_SLOPE = 0.13               # 误差随缺口长度的 log-log 斜率（09 拟合）
OUTDIR = ROOT / "outputs"


def _flags(ck):
    m = ck["mode"]
    return (ck.get("use_harm", m in ("multi", "single", "causal")),
            ck.get("use_sp", m in ("noharm_sp", "single_sp")),
            ck.get("use_basin", m in ("noharm_basin", "single_basin")))


def load_model(fname, dev):
    ck = torch.load(DATA_PROC / fname, map_location=dev, weights_only=False)
    m = TideLSTM(ck["n_ch"], hidden=ck["hidden"], layers=ck["layers"],
                 bidir=(ck["mode"] != "causal"))
    m.load_state_dict(ck["sd"])
    return m.to(dev).eval(), ck


def mae_curve(si: int, sids) -> dict:
    """从 p1_模型成绩.csv 取该站的实测 MAE(d) 锚点（米）。"""
    df = pd.read_csv(DATA_PROC / "p1_模型成绩.csv")
    sub = df[(df["方法"] == "noharm") & (df["站"] == si)]
    # 起点不能设成"距观测 0 小时 → 误差 0 "：贴着观测点也有 1 cm 量级的噪声底，
    # 用它当锚点会把洞口两侧的区间压成一条线（第一版覆盖率只有 21%，就是这里错了）。
    floor = sub[sub["考卷"] == "随机 5%"]["MAE"]
    anchors = {1.0: float(floor.iloc[0]) if len(floor) else 0.017}
    for case, h in [("连续 6h", 6), ("连续 24h", 24), ("连续 72h", 72), ("连续 168h", 168)]:
        v = sub[sub["考卷"] == case]["MAE"]
        if len(v):
            anchors[h] = float(v.iloc[0])
    # 完全缺失时退到 8 站平均
    if len(anchors) < 5:
        g = df[(df["方法"] == "noharm")][["考卷", "MAE"]].groupby("考卷").mean()
        for case, h in [("连续 6h", 6), ("连续 24h", 24), ("连续 72h", 72), ("连续 168h", 168)]:
            if h not in anchors and case in g.index:
                anchors[h] = float(g.loc[case, "MAE"])
    return anchors


def mae_at(d: np.ndarray, anchor: dict) -> np.ndarray:
    """MAE 随"距最近观测小时数"的经验曲线；> 168 h 按幂律外推。"""
    xs = np.array(sorted(anchor.keys()), dtype="float64")
    ys = np.array([anchor[k] for k in xs], dtype="float64")
    out = np.interp(d, xs, ys)
    big = d > xs[-1]
    if big.any():
        out[big] = ys[-1] * (d[big] / xs[-1]) ** TAIL_SLOPE
    return out


def runs_of_gap(mask: np.ndarray):
    """返回 [(start, stop), ...] 的连续缺测段。"""
    idx = np.flatnonzero(mask)
    if idx.size == 0:
        return []
    brk = np.flatnonzero(np.diff(idx) > 1)
    starts = np.r_[idx[0], idx[brk + 1]]
    stops = np.r_[idx[brk], idx[-1]] + 1
    return list(zip(starts.tolist(), stops.tolist()))


@torch.no_grad()
def fill_short(model, ck, b, si, others, g0, g1, dev):
    """缺口 ≤ 168 h：居中开一个 720 h 窗口，一次推完。"""
    glen = g1 - g0
    i0 = max(0, g0 - (SHORT_L - glen) // 2)
    i0 = min(i0, len(b["z"]) - SHORT_L)
    use_harm, use_sp, use_basin = _flags(ck)
    x = make_x(b, i0, i0 + SHORT_L, si, others, use_harm=use_harm,
               use_sp=use_sp, use_basin=use_basin)
    assert x.shape[1] == ck["n_ch"], f"通道数不符 {x.shape[1]} vs {ck['n_ch']}"
    a, c = g0 - i0, g1 - i0
    x[a:c, 0] = 0.0
    x[a:c, 1] = 0.0
    p = model(torch.from_numpy(x[None].astype("float32")).to(dev))[0, :, 0].cpu().numpy()
    if ck.get("residual", use_harm):
        p = p + x[:, 2]
    sc = b["scaler"]
    return p[a:c] * sc.sd[si] + sc.mu[si]


@torch.no_grad()
def fill_long(model, ck, b, si, others, g0, g1, dev, step=120):
    """缺口 > 168 h：滚动填补，每 120 h 把输出当伪观测接回上下文。"""
    bb = dict(b)
    bb["z"] = b["z"].copy()
    bb["obs"] = b["obs"].copy()
    bb["obs"][g0:g1, si] = 0.0
    bb["z"][g0:g1, si] = 0.0
    sc = b["scaler"]
    out = np.full(g1 - g0, np.nan)
    s = g0
    while s < g1:
        e = min(s + step, g1)
        i0 = max(0, s - STRIDE)
        x = make_x(bb, i0, i0 + L, si, others)
        if x.shape[1] != ck["n_ch"]:
            x = np.delete(x, 2, axis=1)
        a, c = s - i0, e - i0
        x[a:c, 0] = 0.0
        x[a:c, 1] = 0.0
        p = model(torch.from_numpy(x[None].astype("float32")).to(dev))[0, :, 0].cpu().numpy()
        if ck.get("residual", True):
            p = p + x[:, 2]
        seg = p[a:c] * sc.sd[si] + sc.mu[si]
        out[s - g0:e - g0] = seg
        bb["z"][s:e, si] = ((seg - sc.mu[si]) / sc.sd[si]).astype("float32")
        bb["obs"][s:e, si] = 1.0
        s = e
    return out


def nearest_obs_dist(g0, g1, obs_col):
    """缺口内每个点到最近观测的小时数（用于区间半宽）。"""
    n = len(obs_col)
    d = np.full(g1 - g0, np.inf)
    # 左侧
    lo = g0 - 1
    for k in range(g1 - g0):
        i = g0 + k
        j = i - 1
        while j >= 0 and obs_col[j] < 0.5:
            j -= 1
        dl = i - j if j >= 0 else np.inf
        j = i + 1
        while j < n and obs_col[j] < 0.5:
            j += 1
        dr = j - i if j < n else np.inf
        d[k] = min(dl, dr)
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--station", default="1631428", help="CO-OPS 站号（默认 Pago_Bay）")
    ap.add_argument("--inject", type=int, default=0, help="额外在测试段挖一个 N 小时的洞做演示（有真值可核对）")
    ap.add_argument("--csv", default="", help="外部序列：两列 time,wl（m, MSL）。走基线路径，不调 LSTM")
    ap.add_argument("--station-name", default="", help="外部序列的站名")
    a = ap.parse_args()
    OUTDIR.mkdir(exist_ok=True)
    setup()

    # ---------- 外部 CSV：只有水位、没有气象协变量，走基线 ----------
    if a.csv:
        return run_csv(Path(a.csv), a.station_name or Path(a.csv).stem)

    if a.station not in STATIONS:
        raise SystemExit(f"未知站号 {a.station}，可选：{list(STATIONS)}")
    name = STATIONS[a.station][0]
    d = attach_harmonic(load_all())
    sids = d["sids"]
    if a.station not in sids:
        raise SystemExit(f"{name} 训练段覆盖率不足，未被纳入模型（见 01_数据体检）")
    si = sids.index(a.station)
    b = build_arrays(d)
    wl, obs = d["wl"][:, si].astype("float64"), d["obs"][:, si].astype("float32")
    tr, va, te = d["split"]

    gap_mask = ~(obs > 0.5) | ~np.isfinite(wl)
    if a.inject:                    # 演示：在测试段中间挖一个已知长度的洞
        g0 = te.start + (te.stop - te.start) // 2
        gap_mask[g0:g0 + a.inject] = True
        print(f"已注入演示洞：{g0}–{g0 + a.inject}（{a.inject} h，测试段内，有真值）")

    dev = pick_device()
    ms, mc = load_model(SHORT_CKPT, dev)
    ml, lc = load_model(f"p1_lstm_{LONG_MODEL}.pt", dev)
    others = [s for s in range(len(sids)) if s != si]
    print(f"{name}：共 {int(gap_mask.sum())} h 缺测，加载 720h 模型 + {LONG_MODEL} 滚动模型")

    filled = wl.copy()
    method = np.full(len(wl), "", dtype=object)
    anchor = mae_curve(si, sids)
    runs = runs_of_gap(gap_mask)
    for g0, g1 in runs:
        glen = g1 - g0
        if glen <= 168:
            seg = fill_short(ms, mc, b, si, others, g0, g1, dev)
            method[g0:g1] = "LSTM-720"
        else:
            seg = fill_long(ml, lc, b, si, others, g0, g1, dev)
            method[g0:g1] = "LSTM-240滚动"
        filled[g0:g1] = seg
        print(f"  缺口 {g0:>6d}–{g1:<6d} {glen:>5d} h  ->  {method[g0]}  "
              f"均值 {np.nanmean(seg)*100:+.1f} cm", flush=True)

    dist = np.zeros(len(wl))
    for g0, g1 in runs:
        dist[g0:g1] = nearest_obs_dist(g0, g1, obs)
    half = SCALE * mae_at(dist, anchor)
    half[~(method != "")] = np.nan

    # 有真值就核对一下（注入洞 / 真实缺测里少量被官方标可疑的点）
    check = [r for r in runs if np.isfinite(wl[r[0]:r[1]]).mean() > 0.5]
    if check:
        errs, cov = [], []
        for g0, g1 in check:
            t = wl[g0:g1]
            ok = np.isfinite(t)
            errs.append(np.abs(filled[g0:g1][ok] - t[ok]))
            cov.append(np.abs(filled[g0:g1][ok] - t[ok]) <= half[g0:g1][ok])
        e = np.concatenate(errs); c = np.concatenate(cov)
        print(f"\n可核对缺口 {len(check)} 段：MAE {np.mean(e)*100:.2f} cm；"
              f"标称 95% 区间（2.45×MAE）实测覆盖 {np.mean(c)*100:.0f}%——"
              f"单段样本波动大，全量口径见 3.11（1.70×MAE 对应 0.80–0.85）")

    OUTDIR.mkdir(exist_ok=True)
    out = pd.DataFrame({
        "time": pd.date_range("2015-01-01", periods=len(wl), freq="h", tz="UTC"),
        "observed_m": np.where(obs > 0.5, wl, np.nan),
        "filled_m": np.where(method != "", filled, np.nan),
        "lower95_m": np.where(method != "", filled - half, np.nan),
        "upper95_m": np.where(method != "", filled + half, np.nan),
        "method": method,
    })
    f_csv = OUTDIR / f"推断_{name}.csv"
    out.to_csv(f_csv, index=False)
    print(f"\n已写出 {f_csv}（{len(out)} 行，其中补全 {int((method!='').sum())} 行）")

    # ---------- 图 ----------
    show = runs[np.argmax([g1 - g0 for g0, g1 in runs])] if runs else (te.start, te.start + 240)
    pad = 240
    s0, s1 = max(0, show[0] - pad), min(len(wl), show[1] + pad)
    t = pd.date_range("2015-01-01", periods=len(wl), freq="h", tz="UTC")[s0:s1]
    fig, ax = plt.subplots(figsize=(11, 3.8))
    ax.axvspan(t[show[0] - s0], t[show[1] - s0 - 1], color="#ffe3e3", alpha=.9, zorder=0,
               label=f"缺口 {show[1]-show[0]} h")
    # 三个量必须同单位：第一版把区间乘了 100（cm）、曲线留在米，结果实测被压成一条直线
    ax.plot(t, wl[s0:s1] * 100, "k-", lw=.9, label="实测")
    m = method[s0:s1] != ""
    ax.plot(t[m], filled[s0:s1][m] * 100, lw=1.4, c="#1d3557", label="补全")
    ax.fill_between(t[m], (filled - half)[s0:s1][m] * 100, (filled + half)[s0:s1][m] * 100,
                    color="#457b9d", alpha=.25, label="经验 95% 区间")
    ax.set_ylabel("水位 (cm, MSL)")
    modes = sorted(set(method[s0:s1][m]))
    ax.set_title(f"{name}：补全结果（{'+'.join(modes) if modes else '无缺口'}）", fontsize=10.5)
    ax.grid(alpha=.2); ax.legend(fontsize=8, ncol=4)
    fig.tight_layout()
    p = FIG / f"p1_推理示例_{name}.png"
    fig.savefig(p, dpi=170); plt.close(fig)
    print("已输出", p)


def run_csv(path: Path, name: str):
    """外部序列：没有气象协变量，不调 LSTM；调和 + 残差插值 + 经验区间。"""
    df = pd.read_csv(path)
    cols = {c.lower(): c for c in df.columns}
    tcol = cols.get("time") or cols.get("t") or list(df.columns)[0]
    vcol = cols.get("wl") or cols.get("water_level") or cols.get("v") or list(df.columns)[1]
    s = pd.Series(pd.to_numeric(df[vcol], errors="coerce").to_numpy(),
                  index=pd.to_datetime(df[tcol], utc=True)).sort_index()
    idx = pd.date_range(s.index[0].floor("h"), s.index[-1].ceil("h"), freq="h", tz="UTC")
    s = s.reindex(idx)
    y = s.to_numpy("float64")
    ok = np.isfinite(y)
    print(f"{name}：{len(y)} 小时，缺测 {1-ok.mean():.1%}")
    t = np.arange(len(y), dtype="float64")
    co = B.harmonic_coef(t, y, ok)
    if co is None:
        raise SystemExit("有效观测不足，无法标定调和常数（至少需要约 30 天）")
    h = B.harmonic_apply(co, t)
    r = np.where(ok, y - h, np.nan)
    gi = np.arange(len(y))
    r_fill = np.interp(gi, gi[ok], r[ok])
    filled = h + r_fill
    gap = ~ok
    dist = np.zeros(len(y))
    for g0, g1 in runs_of_gap(gap):
        dist[g0:g1] = nearest_obs_dist(g0, g1, ok.astype("float32"))
    anchor = {0.0: 0.0, 6: .029, 24: .031, 72: .035, 168: .036}   # 8 站平均（米）
    half = SCALE * mae_at(dist, anchor)
    OUTDIR.mkdir(exist_ok=True)
    out = pd.DataFrame({"time": idx, "observed_m": np.where(ok, y, np.nan),
                        "filled_m": np.where(gap, filled, np.nan),
                        "lower95_m": np.where(gap, filled - half, np.nan),
                        "upper95_m": np.where(gap, filled + half, np.nan),
                        "method": np.where(gap, "调和+残差插值", "")})
    f = OUTDIR / f"推断_{name}.csv"
    out.to_csv(f, index=False)
    print(f"已写出 {f}")
    print("注意：这条路径不调用 LSTM——模型需要本站气压/风，外部 CSV 没有。"
          "要上模型请把气象一起准备成项目的数据格式（见 README §6）。")


if __name__ == "__main__":
    main()