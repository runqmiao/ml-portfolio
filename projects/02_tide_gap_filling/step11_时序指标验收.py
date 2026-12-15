# -*- coding: utf-8 -*-
"""
============================================================
Step 11：换一把尺子 —— 从"平均误差"到"潮汐像不像"
============================================================

【为什么 RMSE 不够】
  前 10 步的主指标是 RMSE。它是个"平均"指标，会把三件不同的事打成一个分：
    ① 整段都低了一点（系统偏差）
    ② 相位晚了 1 小时（高低潮时刻错位）
    ③ 大小潮的振幅没跟上（调制没学到）
  对河口潮位补全，②③ 往往比 ① 更要命：通航窗口、潮位预警看的都是
  "几点高潮、高潮多高"，不是"平均差几厘米"。

【这一步加三个指标，各管一件事】
  ┌ SMAPE ......... 相对误差，有界在 0–200%，跨站点可比（MAPE 会被小值炸掉）
  ├ 逐周期峰值 .... 每个潮周期的高水位：找到没有？晚了多久？高了多少？
  └ 调和一致性 .... 补全段单独做调和分析，M2/K1 的振幅与相位还在不在真值附近

【这一步最值得记住的两个坑】
  坑 1：用 max−min 当"潮差"会算错。
        河口水位混着径流和季节信号，某段极差可能被一次洪水顶到 3 m，
        而真正的潮差只有 1 m 左右。用它归一化，等于把"低频信号没预测到"
        算进了"潮汐错误"。→ 本步改用窗口内拟合出的潮汐振幅做尺度。
  坑 2：振幅比不等于模型能力。
        调和基线是用全序列拟合的（非因果），它的 M2 振幅是"全局平均值"；
        而某个 91 天窗口里真实的 M2 可能比全局弱 17%。
        这时所有以调和为底的模型都会显示"振幅偏大 20%"，
        这 20% 不是网络学错了，是【潮汐本身的季节调制】没被建模。
        本步把这个差异单独量出来，避免把它算到模型头上。

用法::

    ~/anaconda3/envs/celt_env/bin/python step11_时序指标验收.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.metrics import 评估, 逐周期峰值, 调和一致性   # noqa: E402

BASE = Path(__file__).resolve().parent
DATA = BASE / "数据"


def 主函数() -> None:
    d = np.load(DATA / "整块结果.npz", allow_pickle=True)
    t = d["t"]
    x_true = d["x_true"]
    长起, 长长 = d["长起"], d["长长"]

    方法 = [("潮汐", "纯调和基线（Step 3）"),
            ("长_0", "整块模型·单通道"),
            ("长_1", "整块模型·三通道")]

    print(f"长缺口窗口 {len(长起)} 个，总长 {int(长长.sum())} h\n")

    明细 = []
    for i, (s, l) in enumerate(zip(长起, 长长)):
        sl = slice(int(s), int(s) + int(l))
        真 = x_true[sl]
        t_h = np.arange(l, dtype=float)
        窗口起点 = pd.Timestamp(t[int(s)])

        # 这一窗口里"真实潮汐有多强"——后面归一化和解释振幅比都要用
        本窗 = {}
        for 键, _ in 方法:
            预 = d[键][sl]
            e = 评估(真, 预)
            f = 逐周期峰值(真, 预)
            g = 调和一致性(真, 预, t_h)
            明细.append(dict(窗口=i + 1, 起点=str(窗口起点)[:10], 长度h=int(l),
                             方法=键, RMSE=e.rmse, SMAPE=e.smape,
                             峰匹配率=f.匹配率, 峰时刻偏差h=f.时刻偏差_h,
                             峰幅误差=f.幅值相对误差,
                             M2振幅比=g.M2振幅比, M2相位差=g.M2相位差_deg,
                             K1振幅比=g.K1振幅比, K1相位差=g.K1相位差_deg))
            本窗[键] = g

    df = pd.DataFrame(明细)
    df.to_csv(BASE / "结果_时序指标.csv", index=False, encoding="utf-8-sig")

    # ---------- 汇总表 ----------
    print("=" * 96)
    print(f"{'方法':<22}{'RMSE':>8}{'SMAPE':>9}{'峰匹配':>9}{'Δt/h':>7}"
          f"{'峰幅误差':>10}{'M2振幅比':>10}{'M2相位':>9}{'K1相位':>9}")
    print("-" * 96)
    for 键, 名 in 方法:
        g = df[df.方法 == 键]
        print(f"{名:<22}{g.RMSE.mean():>8.3f}{g.SMAPE.mean():>8.1f}%"
              f"{g.峰匹配率.mean() * 100:>8.1f}%{g.峰时刻偏差h.median():>7.2f}"
              f"{g.峰幅误差.mean() * 100:>9.1f}%{g.M2振幅比.mean():>10.3f}"
              f"{g.M2相位差.mean():>+8.1f}°{g.K1相位差.mean():>+8.1f}°")
    print("=" * 96)

    # ---------- 两条必须自己看清楚的结论 ----------
    输的窗口 = df[(df.方法 == "长_1")].RMSE.values > df[(df.方法 == "潮汐")].RMSE.values
    print(f"\n逐窗口比 RMSE：三通道模型赢了 {int((~输的窗口).sum())}/{len(输的窗口)} 个窗口，"
          f"输在窗口 {[int(i) + 1 for i in np.where(输的窗口)[0]]}（RMSE 反而比纯调和基线大）")

    # 点池化 RMSE：把所有窗口的点拼在一起算，和 README 里 0.540 / 0.477 的口径一致
    缺口 = ~d["mask"]
    print("点池化 RMSE（与 README 口径一致）：", end="")
    for 键, 名 in 方法:
        误差 = d[键][缺口] - x_true[缺口]
        print(f"  {名}={float(np.sqrt(np.mean(误差 ** 2))):.3f}", end="")
    print()

    print("\n窗口内真实 M2 振幅 vs 全序列 M2 振幅（解释个别窗口振幅比为什么到 1.2）：")
    from src.metrics import 调和拟合
    全序列 = 调和拟合(np.where(d["mask"], x_true, np.nan),
                     np.arange(len(x_true), dtype=float))["M2"][0]
    比值 = []
    for s, l in zip(长起, 长长):
        sl = slice(int(s), int(s) + int(l))
        窗振幅 = 调和拟合(x_true[sl], np.arange(l, dtype=float))["M2"][0]
        比值.append(窗振幅 / 全序列)
    print(f"  全序列 M2 振幅 = {全序列:.3f} m")
    print("  各窗口真实 M2 / 全序列：", " ".join(f"{v:.2f}" for v in 比值))
    print("  >1 表示这个窗口的 M2 比全局强；以全局调和为底的模型在这里会显示振幅比 <1。")
    print("  换句话说，图 C 里振幅比的漂移主要是【潮汐季节调制】，不是网络学错了。\n")

    # ---------- 图 ----------
    画图(df, 长起, 长长)


def 画图(df: pd.DataFrame, 长起, 长长) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import rcParams

    rcParams["font.sans-serif"] = ["PingFang HK", "Heiti TC", "Songti SC",
                                   "Arial Unicode MS", "SimHei"]
    rcParams["axes.unicode_minus"] = False

    窗 = np.arange(1, len(长起) + 1)
    色 = {"潮汐": "#9aa5b1", "长_0": "#5b8ff9", "长_1": "#e8684a"}

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))

    # 面板 A：逐窗口 RMSE
    ax = axes[0]
    w = 0.26
    for k, (键, 名) in enumerate([("潮汐", "纯调和基线"), ("长_0", "整块·单通道"), ("长_1", "整块·三通道")]):
        v = df[df.方法 == 键].RMSE.values
        ax.bar(窗 + (k - 1) * w, v, w, label=名, color=色[键], edgecolor="k", lw=0.4)
    ax.set_xticks(窗)
    ax.set_xticklabels([f"{int(l)} h" for l in 长长], fontsize=8)
    ax.set_xlabel("缺口窗口（按长度）")
    ax.set_ylabel("RMSE / m")
    ax.set_title("A 逐窗口 RMSE：模型并非每段都赢", fontsize=10)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8, frameon=False)

    # 面板 B：峰值时刻偏差 + 峰幅误差
    ax = axes[1]
    for k, (键, 名) in enumerate([("潮汐", "纯调和基线"), ("长_1", "整块·三通道")]):
        v = df[df.方法 == 键].峰幅误差.values * 100
        ax.bar(窗 + (k - 0.5) * 0.34, v, 0.34, label=名, color=色[键], edgecolor="k", lw=0.4)
    ax2 = ax.twinx()
    for 键, mk in [("潮汐", "o"), ("长_1", "s")]:
        v = df[df.方法 == 键].峰时刻偏差h.values
        ax2.plot(窗, v, mk, ms=5, color="k" if 键 == "潮汐" else "#c0392b",
                 mfc="w", label=f"Δt {键}")
    ax.set_xticks(窗)
    ax.set_xticklabels([str(i) for i in 窗], fontsize=8)
    ax.set_xlabel("缺口窗口")
    ax.set_ylabel("高水位幅值误差 / % 潮差")
    ax2.set_ylabel("高水位时刻偏差 / h")
    ax.set_title("B 逐周期高水位：幅度与时刻", fontsize=10)
    ax.grid(axis="y", alpha=0.25)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=7.5, frameon=False, loc="upper left")

    # 面板 C：调和一致性（振幅比 vs 相位差），以真值为原点
    ax = axes[2]
    for 键, mk in [("潮汐", "o"), ("长_0", "^"), ("长_1", "s")]:
        g = df[df.方法 == 键]
        ax.scatter(g.M2相位差, g.M2振幅比, marker=mk, s=46,
                   facecolor="none", edgecolor=色[键], label=f"M2 · {键}", lw=1.2)
        ax.scatter(g.K1相位差, g.K1振幅比, marker=mk, s=46,
                   facecolor=色[键], edgecolor=色[键], alpha=0.35, lw=1.0)
    ax.axhline(1.0, color="k", lw=0.8, ls="--")
    ax.axvline(0.0, color="k", lw=0.8, ls="--")
    ax.set_xlabel("相位差 / °（空心=M2，实心=K1）")
    ax.set_ylabel("振幅比（预测 / 真值）")
    ax.set_title("C 调和一致性：相位守得住，振幅随窗口漂", fontsize=10)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.5, frameon=False, loc="upper left")

    fig.suptitle("时序指标验收：RMSE 之外的三个视角（8 个长缺口窗口）", fontsize=11.5)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    图 = BASE / "时序指标验收.png"
    fig.savefig(图, dpi=150, bbox_inches="tight")
    print(f"\n已保存: 结果_时序指标.csv 与 {图.name}")


if __name__ == "__main__":
    主函数()
