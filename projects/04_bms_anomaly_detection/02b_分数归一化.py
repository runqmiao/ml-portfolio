# -*- coding: utf-8 -*-
"""
02b_分数归一化.py —— 不重训模型，只改"怎么把重构误差变成异常分数"

【为什么单独写这一步】
  02 训完之后看图会发现：AE 分数**在每个潮汐峰上都周期性地抬起来**。
  这说明模型没把潮汐振幅学准，误差里混着"幅度误差"。后果是阈值必须定得很高，
  慢漂移这种小异常就被压住了。

  直觉的修法是"除以邻域滚动中位"，但这里要验证它到底对不对 —— 结论是**不对**：
  调制周期是 12.4 h，而滚动中位窗口是 7 天，7 天里这个中位几乎是常数，
  除下来等于没除；它真正去掉的是**长期尺度**（季节、年际）的误差水平差异，
  副作用是连"持续几天的漂移"也一起被除掉了（漂移段自己的中位也被抬高）。

  正确的做法是**按潮汐相位分箱归一化**：
    先按"潮位值 + 涨落方向"把每个点分到 40 个箱里，在干净数据上统计每箱的中位误差，
    再用它去除。这样"峰上误差大"这件事被单独建模，剩下的才是真正的不寻常。

  三种打分方式在同一批分数上比较，不重训（省 10 分钟），
  也演示一种很实用的工程习惯：**模型不动，先看后处理能捡回来多少。**

【跑法】
  ~/anaconda3/envs/celt_env/bin/python 02b_分数归一化.py
"""

import json
from pathlib import Path

import numpy as np

结果目录 = Path(__file__).resolve().parent / "results"
LSTM根 = Path("/Users/miaorunqiao/mrq/mrqq/硕士1/硕士1/LSTM补全_从0开始")
容差 = 3
目标误报 = 0.01
平滑窗 = 169
相位箱 = 20        # 潮位值分 20 箱 × 涨/落 2 方向 = 40 个箱


def 膨胀(a, 容差=容差):
    核 = np.ones(2 * 容差 + 1, dtype=bool)
    return np.convolve(a.astype(int), 核, mode="same") > 0


def 点级评估(分, 标, 阈, 容差=容差):
    报警 = 分 > 阈
    if 报警.sum() == 0:
        return dict(P=0.0, R=0.0, F1=0.0)
    真扩, 报扩 = 膨胀(标), 膨胀(报警)
    R = float((标 & 报扩).sum()) / max(int(标.sum()), 1)
    P = float((报警 & 真扩).sum()) / max(int(报警.sum()), 1)
    return dict(P=P, R=R, F1=2 * P * R / max(P + R, 1e-12))


def 段级召回(报警, 事件, 偏移, 容差=容差):
    命中 = 0
    for e in 事件:
        lo = max(0, e["起"] - 偏移 - 容差)
        hi = min(len(报警), e["止"] - 偏移 + 容差)
        if 报警[lo:hi].any():
            命中 += 1
    return 命中 / len(事件)


def 滑动中位归一(分, 窗=平滑窗):
    import warnings

    import pandas as pd
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        base = pd.Series(分).rolling(窗, center=True, min_periods=24).median().to_numpy()
    base = np.where(np.isfinite(base) & (base > 1e-8), base, np.nan)
    return 分 / base


def 相位分箱(潮位):
    """按潮位值分箱 + 涨落方向 → 0..2*相位箱-1 的整数标签。"""
    分位 = np.quantile(潮位, np.linspace(0, 1, 相位箱 + 1))
    分位[0] -= 1e-9
    箱 = np.clip(np.searchsorted(分位, 潮位, side="right") - 1, 0, 相位箱 - 1)
    升 = np.diff(潮位, prepend=潮位[0]) >= 0
    return 箱 * 2 + 升.astype(int)


def 相位归一(分, 标签, 干净掩码):
    """用干净段上每箱的中位误差做分母。干净段没有的箱，退回全局中位。"""
    基 = np.full(len(分), np.nan)
    for b in range(相位箱 * 2):
        选 = (标签 == b) & 干净掩码 & np.isfinite(分)
        if 选.sum() >= 20:
            基[标签 == b] = np.median(分[选])
    全局 = np.median(分[干净掩码 & np.isfinite(分)])
    基 = np.where(np.isfinite(基), 基, 全局)
    return 分 / np.maximum(基, 1e-8)


def main():
    d = np.load(结果目录 / "异常检测_序列.npz")
    va0, va1, te0, te1 = [int(v) for v in d["段"]]
    标全 = d["标"]
    标_te = 标全[te0:te1]
    事件 = json.load(open(结果目录 / "异常检测.json"))["事件"]
    潮位 = np.load(LSTM根 / "数据" / "整块结果.npz")["潮汐"].astype(np.float64)
    标签 = 相位分箱(潮位)
    干净 = np.zeros(len(潮位), dtype=bool)
    干净[:te0] = True                     # 训练段 + 留出段都算"干净"

    候选 = {}
    for 名, 键 in [("AE·电平", "分_电平"), ("AE·谐波残差", "分_残差")]:
        原 = d[键]
        候选[名] = dict(分验=原[va0:va1], 分测=原[te0:te1], 全=原)
        候选[名 + "·滑动中位"] = dict(
            分验=滑动中位归一(原)[va0:va1], 分测=滑动中位归一(原)[te0:te1])
        候 = 相位归一(原, 标签, 干净)
        候选[名 + "·相位归一"] = dict(分验=候[va0:va1], 分测=候[te0:te1], 全=候)

    print(f"干净留出 {va0}–{va1}，测试 {te0}–{te1}，相位箱 {相位箱*2} 个")
    print(f"{'方法':<24}{'阈值':>10}{'P':>8}{'R':>8}{'F1':>8}{'段召回':>9}")
    表 = []
    for 名, x in 候选.items():
        验 = x["分验"][np.isfinite(x["分验"])]
        阈 = float(np.quantile(验, 1 - 目标误报))
        m = 点级评估(x["分测"], 标_te, 阈)
        段召 = 段级召回(x["分测"] > 阈, 事件, te0)
        表.append(dict(方法=名, 阈值=阈, P=m["P"], R=m["R"], F1=m["F1"], 段级召回=段召))
        print(f"{名:<24}{阈:>10.4f}{m['P']*100:>7.1f}%{m['R']*100:>7.1f}%"
              f"{m['F1']*100:>7.1f}%{段召*100:>8.1f}%")

    分类型 = []
    for 类型 in ["尖峰", "漂移", "卡值", "丢失"]:
        子 = [e for e in 事件 if e["类型"] == 类型]
        子标 = np.zeros(te1 - te0, dtype=bool)
        for e in 子:
            子标[e["起"] - te0:e["止"] - te0] = True
        行 = dict(类型=类型, 事件数=len(子))
        for r in 表:
            行[r["方法"]] = 点级评估(候选[r["方法"]]["分测"], 子标, r["阈值"])["R"]
        分类型.append(行)
    print("\n分类型召回：")
    for r in 分类型:
        print(f"  {r['类型']:<4}", " | ".join(f"{k.split('·')[-1]:<5}{v*100:5.1f}%"
                                             for k, v in r.items()
                                             if k not in ("类型", "事件数")))

    json.dump({"表": 表, "分类型": 分类型}, open(结果目录 / "分数归一化.json", "w"),
              indent=1, ensure_ascii=False)

    # 峰/谷误差比：直接量化"分数被潮汐调制得有多厉害"
    峰谷 = {}
    for 名, 键 in [("电平", "分_电平"), ("谐波残差", "分_残差")]:
        s = d[键]
        c = 相位归一(s, 标签, 干净)
        for 方式, v in [("原始", s), ("相位归一", c)]:
            高 = np.nanmean(v[干净 & (潮位 > np.quantile(潮位, 0.9))])
            低 = np.nanmean(v[干净 & (潮位 < np.quantile(潮位, 0.1))])
            峰谷[f"{名}·{方式}"] = float(高 / 低)
    print("\n峰/谷误差比（干净段，潮位最高 10% vs 最低 10%）：")
    for k, v in 峰谷.items():
        print(f"  {k:<16}{v:5.2f}")
    json.dump({"表": 表, "分类型": 分类型, "峰谷比": 峰谷},
              open(结果目录 / "分数归一化.json", "w"), indent=1, ensure_ascii=False)

    画图(候选, 表, 分类型, 标_te, 潮位, 峰谷)
    print("\n已保存 results/分数归一化.json / 分数归一化.png")


def 画图(候选, 表, 分类型, 标_te, 潮位, 峰谷):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import rcParams

    rcParams["font.sans-serif"] = ["Heiti TC", "Songti SC", "Arial Unicode MS",
                                   "PingFang HK", "SimHei"]
    rcParams["axes.unicode_minus"] = False

    fig, axes = plt.subplots(1, 3, figsize=(15.2, 4.5),
                             gridspec_kw=dict(width_ratios=[1.15, 1.0, 1.0], wspace=0.30))

    # A 无异常段：原始 vs 相位归一
    静 = 0
    for i in range(0, len(标_te) - 120, 24):
        if not 标_te[i:i + 120].any():
            静 = i
            break
    lo, hi = 静, 静 + 120
    ax = axes[0]
    原 = 候选["AE·电平"]["分测"][lo:hi]
    相 = 候选["AE·电平·相位归一"]["分测"][lo:hi]
    ax.plot(原, lw=1.1, color="#2980b9", label="原始重构误差（左轴）")
    ax.set_ylim(0, np.nanpercentile(原, 98) * 1.3)
    ax2 = ax.twinx()
    ax2.plot(相, lw=1.1, color="#e74c3c", label="相位归一后（右轴）")
    ax2.set_ylim(0, np.nanpercentile(相, 98) * 1.3)
    ax2.tick_params(labelsize=7, colors="#e74c3c")
    ax.tick_params(labelsize=7)
    ax.set_xlabel("连续 120 h（测试段里的无异常区间）", fontsize=8)
    ax.set_title(f"A 无异常段：峰/谷误差比 {峰谷['电平·原始']:.2f} → "
                 f"{峰谷['电平·相位归一']:.2f}", fontsize=9.2)
    ax.legend(fontsize=6.6, loc="upper left")
    ax2.legend(fontsize=6.6, loc="upper right")

    # B 六种打分方式的召回/F1
    ax = axes[1]
    名 = [r["方法"].replace("AE·", "").replace("·", "\n") for r in 表]
    R = [r["R"] * 100 for r in 表]
    F = [r["F1"] * 100 for r in 表]
    xx = np.arange(len(名))
    ax.bar(xx - 0.2, R, 0.4, color="#e74c3c", edgecolor="k", lw=0.4, label="点级召回")
    ax.bar(xx + 0.2, F, 0.4, color="#95a5a6", edgecolor="k", lw=0.4, label="点级 F1")
    for i, (a, b) in enumerate(zip(R, F)):
        ax.text(i - 0.2, a + 1.5, f"{a:.0f}", ha="center", fontsize=6.5)
        ax.text(i + 0.2, b + 1.5, f"{b:.0f}", ha="center", fontsize=6.5)
    ax.set_xticks(xx)
    ax.set_xticklabels(名, fontsize=6.8)
    ax.set_ylim(0, 118)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=7, loc="upper right")
    ax.set_title("B 统一 1% 误报：三种打分方式", fontsize=9.2)

    # C 分类型召回（两个相位归一的）
    ax = axes[2]
    键 = ["AE·电平·相位归一", "AE·谐波残差·相位归一"]
    类型 = [r["类型"] for r in 分类型]
    xx = np.arange(len(类型))
    for j, k in enumerate(键):
        值 = [r[k] * 100 for r in 分类型]
        ax.bar(xx + (j - 0.5) * 0.38, 值, 0.38, color=["#e74c3c", "#e67e22"][j],
               edgecolor="k", lw=0.4, label=k.replace("AE·", "").replace("·", "-"))
        for i, v in enumerate(值):
            ax.text(i + (j - 0.5) * 0.38, v + 1.5, f"{v:.0f}", ha="center", fontsize=6.8)
    ax.set_xticks(xx)
    ax.set_xticklabels(类型, fontsize=8.5)
    ax.set_ylim(0, 118)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=6.8)
    ax.set_title("C 分类型召回（相位归一）", fontsize=9.2)

    fig.suptitle("换个打分方式：滑动中位不管用，按潮汐相位分箱才管用", fontsize=11)
    fig.savefig(结果目录 / "分数归一化.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
