# -*- coding: utf-8 -*-
"""
训练「统计基线（OLS）+ LSTM 残差修正」的协变量整块模型。

三个模型（同一套代码，只换输入）：
  nei  : 历史 336h = 本站+三邻站残差；缺口内协变量 = van1/Sthelen/Astoria 残差
         基线 = 潮汐 + 三邻站 OLS（0.105）；LSTM 学“OLS 还差的那部分”
  qp   : 历史 336h = 本站残差；缺口内协变量 = 流量 Q、前日 Q1、7 日降水 P7
         基线 = 潮汐 + 流量降水 OLS（0.305）
  all  : 历史 336h = 本站+三邻站残差；缺口内协变量 = 三邻站 + Q/Q1/P7
         基线 = 潮汐 + 全协变量 OLS（0.103）

要点：
  - 只用 2003–2006 的观测点训练（8 段长缺口及附近 336+2184h 窗口全部排除）；
    2007 做验证/早停；2008–2009 只在最后评估。
  - 预测目标 = (本站残差 − OLS 残差预测) / sd_r；最终 = 潮汐 + OLS + 修正 × sd_r。
  - CPU 3 线程 + nice 低优先级，串行训练，MPS 完全不碰。

用法：
  cd projects/02_tide_gap_filling/external_covariates && OMP_NUM_THREADS=3 python -u 训练_协变量模型.py --模型 all
  （不加 --模型 则依次训练 nei / qp / all，并统一出表出图）
"""
import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

HERE = Path(__file__).resolve().parent
PROJ = HERE.parent
DATA = PROJ / "数据"
sys.path.insert(0, str(PROJ))
from src.baselines import 基线_调和分析  # noqa: E402

torch.set_num_threads(3)

L = 336
H_MAX = 2184
批量 = 256
学习率 = 1e-3
轮数上限 = 18
耐心 = 4
随机种子 = 2026
权重目录 = HERE / "权重"

邻站 = ["van1", "Sthelen", "Astoria"]


# ============================================================
# 1. 数据与基线
# ============================================================
def 准备数据():
    zt = np.load(DATA / "水位_主表.npz")
    tt = zt["time"]
    t = pd.to_datetime(tt.astype("datetime64[s]"))
    year = t.year.values
    N = len(t)

    dz = np.load(DATA / "缺损_长缺口.npz")
    x_true = dz["x_true"].astype(np.float64)
    mask = dz["mask"].astype(bool)
    R = np.load(DATA / "整块结果.npz")
    tide = R["潮汐"].astype(np.float64)
    r_true = x_true - tide
    gapm = ~mask

    # 长缺口 8 段
    idx = np.flatnonzero(np.diff(np.r_[0, gapm.astype(int), 0]))
    segs = [(int(a), int(b - a)) for a, b in zip(idx[::2], idx[1::2])]

    # 邻站残差（各自减自身 6 分潮）；Sthelen 的 264h 真缺口用 van1 线性插补
    res = {}
    for s in 邻站:
        res[s] = zt[s].astype(np.float64) - 基线_调和分析(tt, zt[s], verbose=False)
    st = res["Sthelen"].copy()
    ok = np.isfinite(st)
    b, a = np.polyfit(res["van1"][ok], st[ok], 1)
    st[~ok] = a + b * res["van1"][~ok]
    res["Sthelen"] = st

    # 外源：USGS 流量 + Open-Meteo 降水（日尺度，广播到小时）
    days = pd.date_range("2003-01-01", "2009-12-31", freq="D")
    Q = pd.read_csv(HERE / "USGS_14105700_日流量_2003-2009.csv",
                    parse_dates=["date"]).set_index("date")["Q"].reindex(days) / 1000.0
    met = json.load(open(HERE / "openmeteo_portland_daily_2003_2009.json"))["daily"]
    P = pd.Series(met["precipitation_sum"], index=pd.to_datetime(met["time"]), dtype=float).reindex(days)
    Q1 = Q.shift(1).bfill()
    P7 = P.rolling(7).sum().bfill()
    di = days.get_indexer(t.normalize())
    Qh, Q1h, P7h = Q.values[di], Q1.values[di], P7.values[di]

    fitm = mask & (year <= 2006) & np.isfinite(r_true)
    mu_r, sd_r = r_true[fitm].mean(), r_true[fitm].std()

    def 标准化(x, m=None):
        m = fitm & np.isfinite(x) if m is None else m
        return (x - x[m].mean()) / x[m].std()

    # 历史/协变量（标准化后）
    lv = 标准化(r_true)
    nei_std = {s: 标准化(res[s]) for s in 邻站}
    q_std = 标准化(Qh)
    q1_std = 标准化(Q1h)
    p7_std = 标准化(P7h)

    # OLS 基线（只用 2003–2006 观测点拟合）
    def 拟合OLS(cols):
        A = np.column_stack([np.ones(N)] + cols)
        co = np.linalg.lstsq(A[fitm], r_true[fitm], rcond=None)[0]
        return A @ co, co

    nei_cols = [res[s] for s in 邻站]
    qp_cols = [Qh, Q1h, P7h]
    base_nei, co_nei = 拟合OLS(nei_cols)
    base_qp, co_qp = 拟合OLS(qp_cols)
    base_all, co_all = 拟合OLS(nei_cols + qp_cols)

    return dict(t=t, tt=tt, year=year, N=N, x_true=x_true, mask=mask, gapm=gapm, tide=tide,
                r_true=r_true, segs=segs, fitm=fitm, mu_r=mu_r, sd_r=sd_r,
                lv=lv, nei_std=nei_std, q_std=q_std, q1_std=q1_std, p7_std=p7_std,
                base_nei=base_nei, base_qp=base_qp, base_all=base_all,
                co_nei=co_nei, co_qp=co_qp, co_all=co_all)


def 模型输入(数据, 名称):
    """返回 (历史通道 (N,C), 协变量 (N,K), OLS 基线 (N,))，均已对齐到 N。"""
    h_nei = np.column_stack([数据["lv"]] + [数据["nei_std"][s] for s in 邻站]).astype(np.float32)
    h_qp = 数据["lv"][:, None].astype(np.float32)
    c_nei = np.column_stack([数据["nei_std"][s] for s in 邻站]).astype(np.float32)
    c_qp = np.column_stack([数据["q_std"], 数据["q1_std"], 数据["p7_std"]]).astype(np.float32)
    if 名称 == "nei":
        return h_nei, c_nei, 数据["base_nei"]
    if 名称 == "qp":
        return h_qp, c_qp, 数据["base_qp"]
    if 名称 == "all":
        return h_nei, np.column_stack([c_nei, c_qp]).astype(np.float32), 数据["base_all"]
    raise ValueError(名称)


# ============================================================
# 2. 模型
# ============================================================
class 协变量LSTM(nn.Module):
    def __init__(self, 历史通道, 协变量数, 隐藏=64, 层数=2, dropout=0.1):
        super().__init__()
        self.lstm = nn.LSTM(历史通道, 隐藏, 层数, batch_first=True,
                            dropout=dropout if 层数 > 1 else 0.0)
        self.头 = nn.Sequential(
            nn.Linear(隐藏 + 协变量数, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )

    def forward(self, 历史, 协变量):
        # 历史 (B,L,C)；协变量 (B,H,K) → (B,H) 标准化修正量
        out, _ = self.lstm(历史)
        h = out[:, -1, :].unsqueeze(1).expand(-1, 协变量.shape[1], -1)
        return self.头(torch.cat([h, 协变量], dim=-1)).squeeze(-1)


def 造训练集(数据, 历史, 协变量, 基线, 名称):
    """按 2003–2006 训练 / 2007 验证，造 (X_hist, X_cov, Y_corr) 张量。"""
    N = 数据["N"]
    bad = (~数据["mask"]).astype(np.int32)
    cs = np.r_[0, np.cumsum(bad)]          # 区间内缺测数 = cs[b] - cs[a]
    yr = 数据["year"]
    base_std = (基线 - 数据["mu_r"]) / 数据["sd_r"]
    y_all = ((数据["r_true"] - 基线) / 数据["sd_r"]).astype(np.float32)

    def 选(split):
        idx = np.arange(L, N - H_MAX + 1, 2)
        clean = (cs[idx + H_MAX] - cs[idx - L]) == 0
        if split == "train":
            keep = (yr[idx] <= 2006) & (yr[idx + H_MAX - 1] <= 2006)
        else:
            keep = (yr[idx] == 2007) & (yr[idx + H_MAX - 1] == 2007)
        return idx[clean & keep]

    def 打包(idx):
        偏 = np.arange(L)[None, :] - L
        偏y = np.arange(H_MAX)[None, :]
        Xh = 历史[idx[:, None] + 偏]             # (n,L,C)
        Xc = 协变量[idx[:, None] + 偏y]           # (n,H,K)
        Y = y_all[idx[:, None] + 偏y]
        return (torch.from_numpy(Xh.astype(np.float32)),
                torch.from_numpy(Xc.astype(np.float32)),
                torch.from_numpy(Y.astype(np.float32)))

    tr, va = 选("train"), 选("val")
    return 打包(tr), 打包(va), len(tr), len(va)


# ============================================================
# 3. 训练
# ============================================================
def 训练模型(名称, 数据, 历史, 协变量, 基线, 轮数=轮数上限, 耐心度=耐心):
    torch.manual_seed(随机种子)
    np.random.seed(随机种子)
    (Xh, Xc, Y), (Vh, Vc, Vy), n_tr, n_va = 造训练集(数据, 历史, 协变量, 基线, 名称)
    print(f"[{名称}] 训练样本 {n_tr}，验证样本 {n_va}，历史通道 {历史.shape[1]}，协变量 {协变量.shape[1]}", flush=True)

    模型 = 协变量LSTM(历史.shape[1], 协变量.shape[1])
    参数 = sum(p.numel() for p in 模型.parameters())
    print(f"[{名称}] 参数量 {参数:,}", flush=True)

    损失函数 = nn.MSELoss()
    优化器 = torch.optim.Adam(模型.parameters(), lr=学习率, weight_decay=1e-5)
    训载 = DataLoader(TensorDataset(Xh, Xc, Y), batch_size=批量, shuffle=True)
    验载 = DataLoader(TensorDataset(Vh, Vc, Vy), batch_size=批量)

    最优 = float("inf")
    最优轮 = 0
    最优权重 = None
    无改善 = 0
    for 轮 in range(1, 轮数 + 1):
        t0 = time.time()
        模型.train()
        累计, 数 = 0.0, 0
        for xb, cb, yb in 训载:
            优化器.zero_grad()
            损失 = 损失函数(模型(xb, cb), yb)
            损失.backward()
            torch.nn.utils.clip_grad_norm_(模型.parameters(), 1.0)
            优化器.step()
            累计 += 损失.item() * len(xb); 数 += len(xb)
        训均 = 累计 / 数

        模型.eval()
        累计, 数 = 0.0, 0
        with torch.no_grad():
            for xb, cb, yb in 验载:
                累计 += 损失函数(模型(xb, cb), yb).item() * len(xb); 数 += len(xb)
        验均 = 累计 / 数
        标记 = ""
        if 验均 < 最优 - 1e-6:
            最优, 最优轮, 无改善 = 验均, 轮, 0
            最优权重 = copy.deepcopy(模型.state_dict())
            标记 = " *"
        else:
            无改善 += 1
        print(f"[{名称}] 轮 {轮:2d}  训练 {训均:.4f}  验证 {验均:.4f}  "
              f"(验证RMSE {np.sqrt(验均) * 数据['sd_r']:.4f} m)  {time.time() - t0:.0f}s{标记}", flush=True)
        if 无改善 >= 耐心度:
            print(f"[{名称}] 早停于第 {轮} 轮，最佳第 {最优轮} 轮", flush=True)
            break

    模型.load_state_dict(最优权重)
    模型.eval()
    权重目录.mkdir(exist_ok=True)
    torch.save({"state_dict": 最优权重, "历史通道": 历史.shape[1], "协变量数": 协变量.shape[1],
                "最佳轮": 最优轮, "验证MSE": 最优}, 权重目录 / f"协变量LSTM_{名称}.pt")
    return 模型, 参数, 最优轮


def 预测段(模型, 数据, 历史, 协变量, 基线, 起点, 长度):
    窗 = 历史[起点 - L:起点][None]                       # (1,L,C)
    协 = 协变量[起点:起点 + 长度][None]                    # (1,len,K)
    with torch.no_grad():
        corr = 模型(torch.from_numpy(窗.astype(np.float32)),
                   torch.from_numpy(协.astype(np.float32)))[0].numpy()
    return 数据["tide"][起点:起点 + 长度] + 基线[起点:起点 + 长度] + corr * 数据["sd_r"]


# ============================================================
# 4. 评估与出图
# ============================================================
def 指标(pred, x_true, m):
    e = pred[m] - x_true[m]
    return (float(np.sqrt(np.mean(e ** 2))),
            float(np.mean(np.abs(e))),
            float(1 - np.sum(e ** 2) / np.sum((x_true[m] - x_true[m].mean()) ** 2)))


def 评估(数据, 型号与预测):
    segs = 数据["segs"]
    x_true, gapm, t = 数据["x_true"], 数据["gapm"], 数据["t"]
    oos = gapm & (数据["year"] >= 2007)
    rows = []
    for 名称, pred in 型号与预测.items():
        r, ma, r2 = 指标(pred, x_true, gapm)
        r_o, ma_o, r2_o = 指标(pred, x_true, oos)
        rows.append(dict(方法=名称, RMSE=r, MAE=ma, R2=r2, 样本外RMSE=r_o, 样本外R2=r2_o))
    tab = pd.DataFrame(rows).sort_values("RMSE")

    seg_rows = []
    for 名称, pred in 型号与预测.items():
        for j, (s, l) in enumerate(segs):
            seg_rows.append(dict(方法=名称, 段=j + 1, 长度=l,
                                 RMSE=float(np.sqrt(np.mean((pred[s:s + l] - x_true[s:s + l]) ** 2)))))
    seg_tab = pd.DataFrame(seg_rows)
    return tab, seg_tab


def 画图(数据, 型号与预测, seg_tab, 短缺口结果, 保存路径):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Arial Unicode MS"]
    plt.rcParams["axes.unicode_minus"] = False

    x_true, tide, segs = 数据["x_true"], 数据["tide"], 数据["segs"]
    s, l = segs[3]
    win = 360
    xday = (np.arange(l - win + 1) + win / 2) / 24.0
    icol = {k: i for i, k in enumerate(型号与预测)}

    fig, ax = plt.subplots(2, 2, figsize=(13, 8.5), constrained_layout=True)

    # (a) 段4 15 天滑动均值
    a0 = ax[0, 0]
    画 = ["真值"]
    if "真值" in icol:
        真 = np.load(DATA / "缺损_长缺口.npz")["x_true"]
        a0.plot(xday, np.convolve(真[s:s + l], np.ones(win) / win, mode="valid"), "k-", lw=2.2, label="真值")
    for nm, st, lw in [("潮汐（调和）", "--", 1.2), ("整块三通道 LSTM（现有）", "-", 1.4),
                       ("潮汐+邻站 OLS", "-", 1.3), ("LSTM+邻站", "-", 1.7),
                       ("LSTM+邻站+流量降水", "-", 1.7)]:
        if nm in 型号与预测:
            a0.plot(xday, np.convolve(型号与预测[nm][s:s + l], np.ones(win) / win, mode="valid"),
                    st, lw=lw, label=nm)
    a0.set_title("(a) 段4（91 天洪水）：15 天滑动均值")
    a0.set_xlabel("缺口内天数"); a0.set_ylabel("水位 (m)"); a0.legend(fontsize=8)

    # (b) 8 段逐段 RMSE 柱
    a1 = ax[0, 1]
    show = ["潮汐（调和）", "整块三通道 LSTM（现有）", "潮汐+邻站 OLS", "LSTM+邻站", "LSTM+邻站+流量降水"]
    show = [x for x in show if x in 型号与预测]
    wide = seg_tab.pivot(index="段", columns="方法", values="RMSE")
    xb = np.arange(1, 9); w = 0.8 / len(show)
    short_lab = {"潮汐（调和）": "调和", "整块三通道 LSTM（现有）": "整块LSTM",
                 "潮汐+邻站 OLS": "邻站OLS", "LSTM+邻站": "LSTM+邻站", "LSTM+邻站+流量降水": "LSTM+全部"}
    for k, nm in enumerate(show):
        a1.bar(xb + (k - (len(show) - 1) / 2) * w, wide[nm].values, w, label=short_lab.get(nm, nm))
    a1.set_xticks(xb); a1.set_xlabel("缺口段"); a1.set_ylabel("RMSE (m)")
    a1.set_title("(b) 8 段长缺口逐段 RMSE"); a1.legend(fontsize=8)

    # (c) 段4 前 120 h 逐时放大
    a2 = ax[1, 0]
    zoom = 120
    hh = np.arange(zoom)
    a2.plot(hh, x_true[s:s + zoom], "k-", lw=1.8, label="真值")
    a2.plot(hh, tide[s:s + zoom], "--", lw=1.0, label="调和")
    for nm in ["整块三通道 LSTM（现有）", "潮汐+邻站 OLS", "LSTM+邻站", "LSTM+邻站+流量降水"]:
        if nm in 型号与预测:
            a2.plot(hh, 型号与预测[nm][s:s + zoom], lw=1.0, label=short_lab.get(nm, nm))
    a2.set_title("(c) 段4 前 120 h 逐时放大")
    a2.set_xlabel("缺口内小时"); a2.set_ylabel("水位 (m)"); a2.legend(fontsize=7, ncol=2)

    # (d) 短缺口 vs 长缺口 RMSE
    a3 = ax[1, 1]
    if 短缺口结果:
        候选 = ["潮汐（调和）", "整块三通道 LSTM（现有）", "潮汐+邻站 OLS", "LSTM+邻站", "LSTM+邻站+流量降水"]
        names = [k for k in 候选 if k in 短缺口结果]; vals = [短缺口结果[k] for k in names]
        cols = ["tab:gray", "tab:blue", "tab:orange", "tab:red", "tab:purple"][:len(names)]
        a3.bar(np.arange(len(names)), vals, color=cols)
        a3.set_xticks(np.arange(len(names)))
        a3.set_xticklabels([short_lab.get(k, k) for k in names], fontsize=9)
        for i, v in enumerate(vals):
            a3.text(i, v + 0.005, f"{v:.3f}", ha="center", fontsize=8)
        a3.set_ylabel("RMSE (m)"); a3.set_title("(d) 短缺口（有 336h 历史者）：RMSE")
    fig.savefig(保存路径, dpi=150)
    print("已保存:", 保存路径, flush=True)


def 短缺口评估(数据, 型号与预测):
    """在 40 段短缺口（跳过缺口前不足 336h 的）上评同样几个模型。"""
    ds = np.load(DATA / "缺损_短缺口.npz")
    x_s = ds["x_true"].astype(np.float64)
    bad = ~ds["mask"].astype(bool)
    idx = np.flatnonzero(np.diff(np.r_[0, bad.astype(int), 0]))
    segs = [(int(a), int(b - a)) for a, b in zip(idx[::2], idx[1::2])]
    可用 = [(s, l) for s, l in segs if s >= L]
    点数 = sum(l for _, l in 可用)
    R = np.load(DATA / "整块结果.npz")
    out = {}
    for nm, pred in 型号与预测.items():
        if nm == "整块三通道 LSTM（现有）":
            pred = R["短_1"]                  # 现有整块模型在短缺口上的预测（长_1 在短缺口是 NaN）
        e = np.concatenate([pred[s:s + l] - x_s[s:s + l] for s, l in 可用])
        out[nm] = float(np.sqrt(np.mean(e ** 2)))
    return out, len(可用), 点数


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--模型", default="all", choices=["nei", "qp", "all", "全部"])
    ap.add_argument("--轮数", type=int, default=轮数上限)
    ap.add_argument("--只画图", action="store_true", help="不训练，直接读 协变量预测_*.npz 重新出表出图")
    args = ap.parse_args()

    数据 = 准备数据()
    print("mu_r=%.4f sd_r=%.4f" % (数据["mu_r"], 数据["sd_r"]), flush=True)
    print("OLS 系数 nei=%s qp=%s all=%s" % (np.round(数据["co_nei"], 4), np.round(数据["co_qp"], 4), np.round(数据["co_all"], 4)), flush=True)

    名字列表 = ["nei", "qp", "all"] if args.模型 == "全部" else [args.模型]
    预测存 = {}
    if args.只画图:
        名字列表 = []
        for 名称 in ["nei", "qp", "all"]:
            f = HERE / f"协变量预测_{名称}.npz"
            if f.exists():
                预测存[名称] = np.load(f)["预测"]
    for 名称 in 名字列表:
        历史, 协变量, 基线 = 模型输入(数据, 名称)
        模型, 参数, 最佳轮 = 训练模型(名称, 数据, 历史, 协变量, 基线, 轮数=args.轮数)
        # 8 段长缺口逐段预测
        all_pred = np.full(数据["N"], np.nan)
        for s, l in 数据["segs"]:
            all_pred[s:s + l] = 预测段(模型, 数据, 历史, 协变量, 基线, s, l)
        # 顺带把短缺口也补上（只补缺口前有 336h 历史的段），用于短缺口对比
        ds = np.load(DATA / "缺损_短缺口.npz")
        bad_s = ~ds["mask"].astype(bool)
        ii = np.flatnonzero(np.diff(np.r_[0, bad_s.astype(int), 0]))
        短段 = [(int(a), int(b - a)) for a, b in zip(ii[::2], ii[1::2]) if a >= L]
        for s, l in 短段:
            all_pred[s:s + l] = 预测段(模型, 数据, 历史, 协变量, 基线, s, l)
        预测存[名称] = all_pred
        np.savez_compressed(HERE / f"协变量预测_{名称}.npz", 预测=all_pred)
        print(f"[{名称}] 8 段长缺口 RMSE = {指标(all_pred, 数据['x_true'], 数据['gapm'])[0]:.4f}", flush=True)

    # 汇总：所有已训练模型都放进对比
    R = np.load(DATA / "整块结果.npz")
    型号与预测 = {
        "潮汐（调和）": 数据["tide"],
        "整块三通道 LSTM（现有）": R["长_1"],
        "潮汐+邻站 OLS": 数据["tide"] + 数据["base_nei"],
        "潮汐+流量降水 OLS": 数据["tide"] + 数据["base_qp"],
        "潮汐+邻站+流量降水 OLS": 数据["tide"] + 数据["base_all"],
    }
    展示名 = {"nei": "LSTM+邻站", "qp": "LSTM+流量降水", "all": "LSTM+邻站+流量降水"}
    for 名称, p in 预测存.items():
        型号与预测[展示名[名称]] = p
    # 也补上之前轮次已训练的
    for 名称 in ["nei", "qp", "all"]:
        f = HERE / f"协变量预测_{名称}.npz"
        if 名称 not in 预测存 and f.exists():
            型号与预测[展示名[名称]] = np.load(f)["预测"]

    tab, seg_tab = 评估(数据, 型号与预测)
    print("\n=== 长缺口 8 段总表 ===")
    print(tab.to_string(index=False, float_format=lambda v: "%.3f" % v), flush=True)
    print("\n=== 逐段 RMSE ===")
    print(seg_tab.pivot(index="段", columns="方法", values="RMSE").round(3).to_string(), flush=True)
    tab.to_csv(HERE / "协变量模型_总表.csv", index=False, encoding="utf-8-sig")
    seg_tab.to_csv(HERE / "协变量模型_逐段.csv", index=False, encoding="utf-8-sig")

    短缺口结果, nseg, npt = 短缺口评估(数据, 型号与预测)
    print(f"\n=== 短缺口（{nseg} 段，{npt} 点）===", flush=True)
    for k, v in 短缺口结果.items():
        print(f"  {k:<20s} {v:.4f}", flush=True)
    pd.DataFrame([{"方法": k, "短缺口RMSE": v} for k, v in 短缺口结果.items()]).to_csv(
        HERE / "协变量模型_短缺口.csv", index=False, encoding="utf-8-sig")

    np.savez_compressed(HERE / "协变量模型预测.npz", **{k: v for k, v in 型号与预测.items()})
    画图(数据, 型号与预测, seg_tab, 短缺口结果, HERE / "协变量模型_对比.png")


if __name__ == "__main__":
    main()