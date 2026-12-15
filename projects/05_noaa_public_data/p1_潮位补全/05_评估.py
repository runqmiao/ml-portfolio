# -*- coding: utf-8 -*-
"""P1 第 5 步：评估 + 出图。

评估必须复现 03 那张考卷（同 seed / 同窗口 / 同缺口），否则模型和基线不在同一考场。
产出：
  p1_模型成绩.csv   逐站逐考卷指标
  p1_方法对比.csv   基线 vs 各消融
  fig: 误差随缺口长度、补全前后对比、逐站柱状、消融、误差剖面、训练曲线
"""
from __future__ import annotations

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
from src.cases import CASES, mask_for, window_starts
from src.config import DATA_PROC, FIG, SEED, STATIONS
from src.metrics import all_metrics
from src.models import TideLSTM, pick_device
from src.tide_pipe import (L, attach_basin, attach_harmonic, attach_spatial, build_arrays,
                           load_all, make_x)

from src.plotting import setup as setup_plot
setup_plot()
STRIDE = L // 2
MODES = ["multi", "single", "causal", "noharm", "noharm_sp",
         "noharm_basin", "single_basin"]   # 后两个是 3.19 的负结果，并入主表以便同口径对比
LBL = {"multi": "LSTM 多站+调和", "single": "LSTM 单站", "causal": "LSTM 单向(实时)",
       "noharm": "LSTM 无调和先验",
       "noharm_sp": "LSTM 无调和 + NCEP 空间场",
       "noharm_basin": "LSTM 无调和 + 大尺度代理",
       "single_basin": "LSTM 单站 + 大尺度代理"}


def load_model(mode: str, dev):
    f = DATA_PROC / f"p1_lstm_{mode}.pt"
    if not f.exists():
        return None
    ck = torch.load(f, map_location=dev, weights_only=False)
    m = TideLSTM(ck["n_ch"], hidden=ck["hidden"], layers=ck["layers"],
                 bidir=(ck["mode"] != "causal"))
    m.load_state_dict(ck["sd"]); m.to(dev).eval()
    return m, ck


@torch.no_grad()
def infer(model, ck, bundle, te, si, starts, masks, dev):
    S = bundle["z"].shape[1]
    # 单站族有三个名字（single / single_sp / single_nh / single_basin），只认 "single" 会漏
    others = [] if ck["mode"].startswith("single") else [s for s in range(S) if s != si]
    # 每个检查点自带"用了哪些输入"的元信息；老检查点没有这两个键，就按 mode 名推断
    use_harm = ck.get("use_harm", ck["mode"] != "noharm")
    use_sp = ck.get("use_sp", "sp" in str(ck["mode"]))
    use_basin = ck.get("use_basin", "basin" in str(ck["mode"]))
    xs = []
    for wi, s0 in enumerate(starts):
        i0 = te.start + s0
        x = make_x(bundle, i0, i0 + L, si, others, use_harm=use_harm, use_sp=use_sp,
                   use_basin=use_basin)
        assert x.shape[1] == ck["n_ch"], f"{ck['mode']} 通道数不符：拼出 {x.shape[1]}，检查点 {ck['n_ch']}"
        gap = masks[wi]
        x[:, 0] = np.where(gap, 0.0, x[:, 0])
        x[:, 1] = np.where(gap, 0.0, x[:, 1])
        xs.append(x)
    X = torch.from_numpy(np.stack(xs).astype("float32")).to(dev)
    outs = []
    for k in range(0, len(X), 32):
        xb = X[k:k + 32]
        y = model(xb)
        if ck.get("residual", False):
            y = y + xb[:, :, 2:3]       # 加回调和先验（注意三维索引：通道在最外层之后的最后一维）
        outs.append(y.cpu().numpy()[..., 0])
    out = outs
    return np.concatenate(out)


def main():
    d = load_all()
    d = attach_harmonic(d)
    sids, wl, obs = d["sids"], d["wl"], d["obs"]
    tr, va, te = d["split"]
    n_test = te.stop - te.start
    starts = window_starts(n_test, L, STRIDE)
    floor = 0.2 * np.nanstd(np.where(obs[tr], wl[tr], np.nan), axis=0)
    mu = np.nanmean(np.where(obs[tr], wl[tr], np.nan), axis=0)
    sd = np.nanstd(np.where(obs[tr], wl[tr], np.nan), axis=0)
    sd[sd < 1e-6] = 1.0

    bundle = build_arrays(d)
    if any("sp" in str(m) for m in MODES):
        d = attach_spatial(d)
        bundle = build_arrays(d)
    bundle_basin = bundle
    if any("basin" in str(m) for m in MODES):
        d = attach_basin(d)
        bundle_basin = build_arrays(d)
        if "basin" not in bundle_basin:     # 没挂上就报错，别静默退化成"和 noharm 一样"
            raise RuntimeError("attach_basin 后 bundle 里没有 basin，检查 src/basin.py 缓存")
    dev = pick_device()
    models = {m: load_model(m, dev) for m in MODES}
    models = {k: v for k, v in models.items() if v is not None}
    print("已加载模型：", list(models))

    rows, samples, prof = [], {}, {}
    for si, sid in enumerate(sids):
        for cname, kind, param in CASES:
            masks = mask_for(cname, kind, param, len(starts), L, SEED + si)
            for mode, (model, ck) in models.items():
                bb = bundle_basin if ck.get("use_basin", "basin" in str(ck["mode"])) else bundle
                pz = infer(model, ck, bb, te, si, starts, masks, dev)
                P, Y, M = [], [], []
                for wi, s0 in enumerate(starts):
                    i0 = te.start + s0
                    P.append(pz[wi] * sd[si] + mu[si])
                    Y.append(wl[i0:i0 + L, si])
                    M.append(masks[wi])
                    if si == 0 and cname == "连续 72h" and wi < 3:
                        samples.setdefault(mode, []).append(P[-1].copy())
                P, Y, M = np.array(P), np.array(Y), np.array(M)
                rows.append({"站": si, "考卷": cname, "方法": mode,
                             **all_metrics(Y, P, M, floor[si])})
                if cname == "连续 168h":
                    e = []
                    for wi in range(len(starts)):
                        i0 = te.start + starts[wi]
                        e.append(np.abs(P[wi] - wl[i0:i0 + L, si])[masks[wi]])
                    prof.setdefault(mode, []).append(np.concatenate(e))
        print(f"  {STATIONS[sid][0]} 完成")

    df = pd.DataFrame(rows)
    df.to_csv(DATA_PROC / "p1_模型成绩.csv", index=False)

    # ---------- 指标表 ----------
    base = pd.read_csv(DATA_PROC / "p1_基线成绩.csv")
    base["方法"] = base["方法"].map({"前值填充": "LOCF", "线性插值": "线性插值",
                                  "调和+残差插值": "调和+残差"})
    mdl = df.copy()
    mdl["方法"] = mdl["方法"].map(LBL)
    both = pd.concat([base[["考卷", "方法", "MAE", "RMSE", "R2", "MAPE%"]],
                      mdl[["考卷", "方法", "MAE", "RMSE", "R2", "MAPE%"]]], ignore_index=True)
    tab = both.groupby(["考卷", "方法"])[["MAE", "RMSE", "R2", "MAPE%"]].mean().reset_index()
    tab["考卷"] = pd.Categorical(tab["考卷"], [c[0] for c in CASES], ordered=True)
    tab = tab.sort_values(["考卷", "方法"])
    tab.to_csv(DATA_PROC / "p1_方法对比.csv", index=False)

    piv = tab.pivot(index="考卷", columns="方法", values="MAE").reindex([c[0] for c in CASES])
    print("\n平均 MAE（m）")
    print(piv.round(4).to_string())
    print("\n平均 RMSE（m）")
    print(tab.pivot(index="考卷", columns="方法", values="RMSE").reindex([c[0] for c in CASES]).round(4).to_string())

    # ---------- 图1 误差随缺口 ----------
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2), dpi=170)
    # 7 条线必须 7 种颜色 —— 第一版 LOCF/线性插值 都是灰、调和+残差 与 LSTM 单向 都是蓝，
    # 图上两条线同色，读图的人会把结论读反。
    colors = {"LOCF": "#bdbdbd", "线性插值": "#8c8c8c", "调和+残差": "#111111",
              "LSTM 多站+调和": "#2a9d8f", "LSTM 单站": "#e9c46a",
              "LSTM 单向(实时)": "#9b5de5", "LSTM 无调和先验": "#e63946",
              # 新加的两条必须与已有 9 条都不撞色：第一版给了 single_basin 一个和
              # "多站+调和" 相同的青绿，图上两条线完全分不开（踩坑 47）
              "LSTM 无调和 + 大尺度代理": "#606c38", "LSTM 单站 + 大尺度代理": "#bc6c25"}
    styles = {"LOCF": "--", "线性插值": ":", "调和+残差": "-"}
    for ax, kind, xs, xl, tick in [
            (axes[0], "rand", [0.05, 0.1, 0.2], "随机散点缺失率", ["5%", "10%", "20%"]),
            (axes[1], "block", [6, 24, 72, 168], "连续缺口长度 (h)", ["6", "24", "72", "168"])]:
        names = [c[0] for c in CASES if c[1] == kind]
        for meth in piv.columns:
            y = [piv.loc[n, meth] * 100 for n in names]
            c = colors.get(meth, None); ls = styles.get(meth, "-")
            ax.plot(xs, y, marker="o", ls=ls, label=meth, lw=1.8, color=c)
        ax.set_xlabel(xl); ax.set_ylabel("MAE (cm)")
        ax.set_xticks(xs); ax.set_xticklabels(tick)
        ax.grid(alpha=.25); ax.legend(fontsize=7)
    fig.suptitle("补全误差：物理基线 vs 双向 LSTM", fontsize=11)
    fig.tight_layout(); fig.savefig(FIG / "p1_误差随缺口.png")

    # ---------- 图2 补全前后对比 ----------
    if samples and "multi" in samples:
        masks = mask_for("连续 72h", "block", 72, len(starts), L, SEED + 0)
        i0 = te.start + starts[0]
        t = np.arange(L)
        truth = wl[i0:i0 + L, 0]
        gap = masks[0]
        fig, ax = plt.subplots(figsize=(10, 3.6), dpi=170)
        ax.axvspan(np.argmax(gap), np.argmax(gap) + gap.sum(), color="#ffe3e3", alpha=.8, zorder=0)
        ax.plot(t, truth, "k-", lw=1.8, label="真值", zorder=5)
        ax.plot(t[~gap], truth[~gap], "o", ms=3, c="#1f6feb", label="可用观测", zorder=4)
        for mode, arr in samples.items():
            ax.plot(t, arr[0], lw=1.2, alpha=.9, label=LBL.get(mode, mode))
        ax.set_xlabel("窗口内小时"); ax.set_ylabel("水位 (m, MSL)")
        ax.set_title(f"{STATIONS[sids[0]][0]}：连续 72 h 缺口补全（粉色=缺口）")
        ax.legend(fontsize=7, ncol=3); ax.grid(alpha=.2)
        fig.tight_layout(); fig.savefig(FIG / "p1_补全对比.png")

    # ---------- 图3 逐站 MAE ----------
    if "multi" in LBL:
        sub = tab[tab["方法"].isin(["调和+残差", LBL["multi"]])]
        fig, ax = plt.subplots(figsize=(8, 3.4), dpi=170)
        w = 0.35
        idx = np.arange(len(STATIONS))
        for k, (key, lab) in enumerate([("base", "调和+残差"), ("multi", LBL["multi"])]):
            if key == "base":
                src = base
                means = [src[(src["方法"] == "调和+残差") & (src["站"] == i)]["MAE"].mean() * 100
                         for i in range(len(sids))]
            else:
                src = df
                means = [src[(src["方法"] == "multi") & (src["站"] == i)]["MAE"].mean() * 100
                         for i in range(len(sids))]
            ax.bar(idx + (k - .5) * w, means, w, label=lab)
        ax.set_xticks(idx); ax.set_xticklabels([STATIONS[s][0] for s in sids], rotation=20, fontsize=8)
        ax.set_ylabel("平均 MAE (cm)"); ax.legend(fontsize=8); ax.grid(axis="y", alpha=.25)
        ax.set_title("逐站补全误差（7 张考卷平均）")
        fig.tight_layout(); fig.savefig(FIG / "p1_逐站误差.png")

    # ---------- 图4 训练曲线 ----------
    fig, ax = plt.subplots(figsize=(5.6, 3.2), dpi=170)
    for mode in models:
        f = DATA_PROC / f"p1_训练曲线_{mode}.csv"
        if f.exists():
            h = np.loadtxt(f, delimiter=",", skiprows=1)
            ax.plot(h[:, 0] + 1, h[:, 2], label=LBL.get(mode, mode), lw=1.5)
    ax.set_xlabel("epoch"); ax.set_ylabel("验证 MSE（标准化单位）")
    ax.set_yscale("log"); ax.grid(alpha=.25); ax.legend(fontsize=7)
    ax.set_title("验证损失")
    fig.tight_layout(); fig.savefig(FIG / "p1_训练曲线.png")

    print("图已输出到", FIG)


if __name__ == "__main__":
    main()