# -*- coding: utf-8 -*-
"""
外源数据试验：长缺口能不能只靠“缺口之外的信息”修好？

三种新方案（都不训练神经网络，只做最小二乘线性回归，用来验证"信息在不在"）：
  C  潮汐 + 邻站残差回归   : 缺口内 van1 / Sthelen / Astoria 的潮汐外残差 -> Lview 残差
  C1 潮汐 + 仅上游 van1    : 只用 1 个邻站
  D  潮汐 + USGS 流量回归   : The Dalles 站日流量（14105700）→ 日均残差
  E  潮汐 + 流量 + 降水回归  : 流量 + Portland 7 日累计降水 → 日均残差

对照组：
  潮汐（6 分潮外推）
  整块三通道 LSTM（已有结果 长_1，RMSE 0.477）

用法：cd projects/02_tide_gap_filling/external_covariates && python 外源数据试验.py
依赖：../ 里的 数据/水位_主表.npz、缺损_长缺口.npz、整块结果.npz、USGS_14105700_日流量_2003-2009.csv、
     openmeteo_portland_daily_2003_2009.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
PROJ = HERE.parent
DATA = PROJ / "数据"
sys.path.insert(0, str(PROJ))
from src.baselines import 基线_调和分析  # noqa: E402

plt.rcParams["font.sans-serif"] = ["Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False


def rmse(a, b):
    ok = ~np.isnan(a) & ~np.isnan(b)
    return float(np.sqrt(np.mean((a[ok] - b[ok]) ** 2)))


def main():
    # ---------- 1. 读数据 ----------
    zt = np.load(DATA / "水位_主表.npz")
    tt = zt["time"]
    t = pd.to_datetime(tt.astype("datetime64[s]"))
    dz = np.load(DATA / "缺损_长缺口.npz")
    x_true, mask = dz["x_true"], dz["mask"]
    R = np.load(DATA / "整块结果.npz")
    tide = R["潮汐"]                      # 6 分潮外推（与主项目同口径）
    r_true = x_true - tide                # 缺口内的真残差（只用于打分）
    gapm = ~mask                          # mask=True 是保留的观测，False 才是缺口考题
    bad = ~mask
    idx = np.flatnonzero(np.diff(np.r_[0, bad.astype(int), 0]))
    segs = [(a, b - a) for a, b in zip(idx[::2], idx[1::2])]   # (起点, 长度)

    # 邻站残差（各自减去自己的 6 分潮）
    res = {s: zt[s] - 基线_调和分析(tt, zt[s], verbose=False)
           for s in ["van1", "Sthelen", "Astoria"]}
    yr = t.year.values
    fitm = mask & (yr <= 2006)            # 拟合只用 2003–2006 的非缺口点

    # ---------- 2. 邻站回归 ----------
    # Sthelen 只有一段 264h 真实缺口，不在 8 段考题里；这里只做兜底插补
    st = res["Sthelen"].copy()
    ok = ~np.isnan(st)
    b, a = np.polyfit(res["van1"][ok], st[ok], 1)
    st[~ok] = a + b * res["van1"][~ok]

    Xall = np.column_stack([np.ones(len(t)), res["van1"], st, res["Astoria"]])
    coef3 = np.linalg.lstsq(Xall[fitm], r_true[fitm], rcond=None)[0]
    r_hat_nei3 = Xall @ coef3
    pred_nei3 = tide + r_hat_nei3

    Xvan = np.column_stack([np.ones(len(t)), res["van1"]])
    coef1 = np.linalg.lstsq(Xvan[fitm], r_true[fitm], rcond=None)[0]
    r_hat_van = Xvan @ coef1
    pred_van = tide + r_hat_van

    # ---------- 3. 流量 + 降水回归（日尺度） ----------
    days = pd.date_range("2003-01-01", "2009-12-31", freq="D")
    Q = pd.read_csv(HERE / "USGS_14105700_日流量_2003-2009.csv",
                    parse_dates=["date"]).set_index("date")["Q"].reindex(days) / 1000.0  # 千 cfs
    met = json.load(open(HERE / "openmeteo_portland_daily_2003_2009.json"))["daily"]
    P = pd.Series(met["precipitation_sum"], index=pd.to_datetime(met["time"]), dtype=float).reindex(days)

    dser = pd.Series(r_true, index=t).resample("D").mean()
    D = pd.DataFrame({"r": dser.values, "Q": Q.values, "P": P.values}, index=days)
    D["Q1"] = D.Q.shift(1).bfill()
    D["P7"] = D.P.rolling(7).sum().bfill()
    gmask = pd.Series(mask, index=t).resample("D").min().values   # 当日全部小时都非缺口
    tr = (D.index.year <= 2006) & gmask

    def fit_daily(cols):
        A = np.column_stack([np.ones(len(D))] + [D[c].values for c in cols])
        co = np.linalg.lstsq(A[tr], D.r.values[tr], rcond=None)[0]
        pr = A @ co
        r2_tr = 1 - np.var(D.r.values[tr] - pr[tr]) / np.var(D.r.values[tr])
        r2_all = 1 - np.var(D.r.values - pr) / np.var(D.r.values)
        return co, pr, r2_tr, r2_all

    co_Q, pr_Q, r2q_tr, r2q_all = fit_daily(["Q", "Q1"])
    co_QP, pr_QP, r2qp_tr, r2qp_all = fit_daily(["Q", "Q1", "P7"])
    pred_Q = tide + pd.Series(pr_Q, index=days).reindex(t.normalize()).values
    pred_QP = tide + pd.Series(pr_QP, index=days).reindex(t.normalize()).values

    print("邻站三通道回归系数 [1, van1, Sthelen, Astoria] =", np.round(coef3, 3))
    print("仅 van1 回归系数 [1, van1] =", np.round(coef1, 3))
    print("流量+前日流量 日模型系数 [1, Q, Q1] =", np.round(co_Q, 4), "R2 训练/全期 %.3f/%.3f" % (r2q_tr, r2q_all))
    print("流量+7日降水 日模型系数 [1, Q, Q1, P7] =", np.round(co_QP, 4), "R2 训练/全期 %.3f/%.3f" % (r2qp_tr, r2qp_all))

    # ---------- 4. 总表 ----------
    methods = {
        "潮汐（6 分潮外推）": tide,
        "整块三通道 LSTM（现有）": R["长_1"],
        "潮汐+流量（OLS）": pred_Q,
        "潮汐+流量+7日降水（OLS）": pred_QP,
        "潮汐+仅 van1 邻站": pred_van,
        "潮汐+三邻站": pred_nei3,
    }
    rows, seg_rows = [], []
    for name, pred in methods.items():
        e = pred[gapm] - x_true[gapm]
        rows.append(dict(方法=name,
                         RMSE=rmse(pred[gapm], x_true[gapm]),
                         MAE=float(np.mean(np.abs(e))),
                         R2=float(1 - np.sum(e ** 2) / np.sum((x_true[gapm] - x_true[gapm].mean()) ** 2))))
        for j, (s, l) in enumerate(segs):
            seg_rows.append(dict(方法=name, 段=j + 1, 长度=l,
                                 真值均值=float(x_true[s:s + l].mean()),
                                 预测均值=float(pred[s:s + l].mean()),
                                 RMSE=rmse(pred[s:s + l], x_true[s:s + l])))
    tab = pd.DataFrame(rows).sort_values("RMSE")
    seg_tab = pd.DataFrame(seg_rows)
    print("\n=== 长缺口 8 段 总表 ===")
    print(tab.to_string(index=False, float_format=lambda v: "%.3f" % v))
    print("\n=== 逐段 RMSE ===")
    print(seg_tab.pivot(index="段", columns="方法", values="RMSE").round(3).to_string())
    tab.to_csv(HERE / "外源试验_总表.csv", index=False, encoding="utf-8-sig")
    seg_tab.to_csv(HERE / "外源试验_逐段.csv", index=False, encoding="utf-8-sig")
    np.savez_compressed(HERE / "外源试验预测.npz", 潮汐=tide, 整块三通道=R["长_1"],
                        流量=pred_Q, 流量降水=pred_QP, 仅van1=pred_van, 三邻站=pred_nei3,
                        三邻站残差=r_hat_nei3)

    # ---------- 5. 画图 2×2 ----------
    s, l = segs[3]                        # 段 4：91 天，最难
    win = 360
    xday = (np.arange(l - win + 1) + win / 2) / 24.0
    fig, ax = plt.subplots(2, 2, figsize=(13, 8), constrained_layout=True)

    # (a) 段4 15 天滑动均值
    a0 = ax[0, 0]
    for arr, style, lab, lw in [
        (x_true[s:s + l], "k-", "真值", 2.2),
        (tide[s:s + l], "--", "纯调和", 1.2),
        (R["长_1"][s:s + l], "-", "整块三通道 LSTM", 1.6),
        (pred_QP[s:s + l], "-", "流量+7日降水 OLS", 1.6),
        (pred_nei3[s:s + l], "-", "三邻站回归", 1.6),
    ]:
        a0.plot(xday, np.convolve(arr, np.ones(win) / win, mode="valid"), style, lw=lw, label=lab)
    a0.set_title("(a) 段4（91 天洪水）：15 天滑动均值")
    a0.set_xlabel("缺口内天数"); a0.set_ylabel("水位 (m)"); a0.legend(fontsize=8)

    # (b) 逐段 RMSE
    a1 = ax[0, 1]
    names = ["潮汐（6 分潮外推）", "整块三通道 LSTM（现有）", "潮汐+流量+7日降水（OLS）", "潮汐+三邻站"]
    short = ["调和", "整块 LSTM", "流量+降水", "三邻站"]
    wide = seg_tab.pivot(index="段", columns="方法", values="RMSE")
    xb = np.arange(1, 9); w = 0.2
    for k, (nm, lab) in enumerate(zip(names, short)):
        a1.bar(xb + (k - 1.5) * w, wide[nm].values, w, label=lab)
    a1.set_xticks(xb); a1.set_xlabel("缺口段"); a1.set_ylabel("RMSE (m)")
    a1.set_title("(b) 8 段长缺口逐段 RMSE：谁在段4 真正救回来")
    a1.legend(fontsize=8)

    # (c) 日尺度：真残差 vs 流量+7日降水预测
    a2 = ax[1, 0]
    m_gap_day = pd.Series(bad, index=t).resample("D").max().values  # 缺口占了的日期
    # 画全期非缺口日 + 缺口日
    a2.scatter(D.r.values[~m_gap_day], pr_QP[~m_gap_day], s=4, alpha=0.25, label="非缺口日")
    a2.scatter(D.r.values[m_gap_day], pr_QP[m_gap_day], s=6, alpha=0.5, color="tab:red", label="缺口日（考题）")
    lim = [-0.9, 1.6]
    a2.plot(lim, lim, "k--", lw=1)
    a2.set_xlim(lim); a2.set_ylim(lim)
    a2.set_xlabel("真日均残差 (m)"); a2.set_ylabel("预测日均残差 (m)")
    a2.set_title("(c) 日尺度：流量+7日降水解释 76% 的日均残差方差")
    a2.legend(fontsize=8)

    # (d) 段4 前 5 天逐小时放大：邻站回归
    a3 = ax[1, 1]
    zoom = 120
    hh = np.arange(zoom)
    a3.plot(hh, x_true[s:s + zoom], "k-", lw=1.6, label="真值")
    a3.plot(hh, tide[s:s + zoom], "--", lw=1.0, label="纯调和")
    a3.plot(hh, R["长_1"][s:s + zoom], lw=1.0, label="整块 LSTM")
    a3.plot(hh, pred_nei3[s:s + zoom], lw=1.0, label="三邻站回归")
    a3.set_title("(d) 段4 前 120 h：邻站回归连均值抬升一起跟上")
    a3.set_xlabel("缺口内小时"); a3.set_ylabel("水位 (m)"); a3.legend(fontsize=7, ncol=2)

    fig.savefig(HERE / "外源数据_对比.png", dpi=150)
    print("\n已保存:", HERE / "外源数据_对比.png")


if __name__ == "__main__":
    main()