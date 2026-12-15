# -*- coding: utf-8 -*-
"""
03_自监督预训练.py —— 掩码重建预训练 + 少样本微调（对应 JD「小样本 / 自监督」）

【这一步要回答的问题】
  JD 写的是「小样本 / 自监督学习」。落到工程上就是一句话：
    **现场能拿到的标注很少（几天），但没标注的原始序列很多（几年），
      能不能先用无标注数据把网络"预训练"一遍，再用几天标注微调，达到"从头训几十天"的效果？**

  这一步必须给出可比的数字，而不是"我们用了自监督"这种空话。所以做成一张表：
    标注量 N ∈ {3, 7, 14, 30} 天 × {从头训, 预训练+微调} → 同一个测试集上的 RMSE / SMAPE。

【任务设定（尽量把变量控制住）】
  · 输入窗 336 h（14 天），中间挖掉一段 72 h 的连续缺口，要求补全这 72 h。
  · 三个通道：[观测电平（缺口处置 0）, 观测掩码, 解析潮汐]。
    给解析潮汐是有意的——那是"物理先验"，和主线 LSTM 项目同款做法。
  · 只用缺口位置的损失训练（我们只关心补得准不准，不关心复现已知点）。

【两阶段】
  阶段一 预训练（无标签）：在前 72% 的序列上，随机遮 20% 的散点 + 一半概率再挖一个 24–120 h 的整段，
                          只算被遮位置的损失。这一步不需要任何"真值标签"，用的是序列自身的重建。
  阶段二 微调（少标签）：只用前 N 天的带标签数据，做"挖 72 h 缺口→补全"的监督训练。

【一个刻意的保守设定】
  预训练语料**只取前 72%**，把最后 28% 完全留作测试。
  真实的"现场无标注数据"其实可以包含测试时段，但那样会被质疑"偷看"，
  这里宁可用更严的口径 —— 结论更硬。

【跑法】
  ~/anaconda3/envs/celt_env/bin/python 03_自监督预训练.py
"""

import json
import os
import time
from pathlib import Path

import numpy as np

根 = Path("/Users/miaorunqiao/mrq/mrqq/硕士1/硕士1/LSTM补全_从0开始")
结果目录 = Path(__file__).resolve().parent / "results"
结果目录.mkdir(exist_ok=True)

L = 168              # 输入窗 7 天（比主线 14 天小，为的是让"几天的标注"也能切出几个窗口）
缺口 = 48            # 要补的缺口 2 天
种子 = 20261130
标注档 = [8, 14, 21, 30, 60]     # 微调可用的标注天数（few-shot 预算）
微调轮数 = 60
预训练轮数 = 15


# ============================================================
# 1. 数据
# ============================================================

def 载入():
    d = np.load(根 / "数据" / "整块结果.npz")
    x = d["x_true"].astype(np.float32)
    潮汐 = d["潮汐"].astype(np.float32)
    掩码 = d["mask"].astype(np.float32)
    n = len(x)
    te0 = int(n * 0.72)
    mu, sd = float(x[:te0].mean()), float(x[:te0].std())
    print(f"序列 {n} h，预训练语料 0–{te0}，测试 {te0}–{n}；"
          f"归一化 均值 {mu:.3f} 标准差 {sd:.3f}")
    return x, 潮汐, 掩码, te0, mu, sd


def 造批(x, 潮汐, 起点, 遮罩):
    """
    按窗口起点取一批样本。
    遮罩 shape (B, L) 的 bool：True = 该点被遮住（要补）。
    返回 输入 (B,3,L) 与 目标 (B,L)。

    ★ 这里有个很容易写错的地方：输入里被遮的点要清零，但**目标不能清**。
      第一版把同一份"清过零"的数组既当输入又当目标，等于让网络学"输出 0"，
      损失会掉得很快但模型是废的。目标必须是未改动的真值。
    """
    真值 = np.stack([x[s:s + L] for s in 起点]).astype(np.float32)
    汐 = np.stack([潮汐[s:s + L] for s in 起点]).astype(np.float32)
    观测 = 真值.copy()
    观测[遮罩] = 0.0                       # 只清输入
    输入 = np.stack([观测, (~遮罩).astype(np.float32), 汐], axis=1)
    return 输入.astype(np.float32), 真值


# ============================================================
# 2. 模型：双向 LSTM + 逐点回归头
# ============================================================

def 建模型(隐=64):
    import torch.nn as nn

    class 掩码补全(nn.Module):
        """
        双向 LSTM：补中间缺口必须看"前后两边"，单向只能看左边。
        输出头对每个时间步回归一个电平值。
        """

        def __init__(self):
            super().__init__()
            self.lstm = nn.LSTM(3, 隐, batch_first=True, bidirectional=True)
            self.头 = nn.Sequential(nn.Linear(隐 * 2, 隐), nn.GELU(),
                                    nn.Linear(隐, 1))

        def forward(self, x):               # x: (B,3,L)
            h, _ = self.lstm(x.transpose(1, 2))
            return self.头(h).squeeze(-1)   # (B,L)

    return 掩码补全()


# ============================================================
# 3. 预训练：随机遮点 + 整段
# ============================================================

def 随机遮罩(rng, 批数, 整段=True):
    """20% 散点；一半样本再挖一个 24–120 h 的整段。"""
    遮 = rng.random((批数, L)) < 0.20
    if 整段:
        选 = rng.random(批数) < 0.5
        for i in np.where(选)[0]:
            宽 = int(rng.integers(24, 121))
            起 = int(rng.integers(0, L - 宽 + 1))
            遮[i, 起:起 + 宽] = True
    # 每个样本至少保证遮住 24 个点，否则损失信号太弱
    for i in range(批数):
        if 遮[i].sum() < 24:
            起 = int(rng.integers(0, L - 24 + 1))
            遮[i, 起:起 + 24] = True
    return 遮


def 训练一步(模型, 优化, 输入, 目标, 损失位置):
    import torch
    X = torch.from_numpy(输入)
    Y = torch.from_numpy(目标)
    M = torch.from_numpy(损失位置.astype(np.float32))
    出 = 模型(X)
    损失 = (((出 - Y) ** 2) * M).sum() / M.sum().clamp(min=1)
    优化.zero_grad()
    损失.backward()
    torch.nn.utils.clip_grad_norm_(模型.parameters(), 1.0)
    优化.step()
    return float(损失.detach())


def 预训练(模型, x, 潮汐, 语料止, 轮数=预训练轮数, 批=64, 学习率=1e-3):
    import torch
    rng = np.random.default_rng(种子)
    优化 = torch.optim.Adam(模型.parameters(), lr=学习率)
    起点池 = np.arange(0, 语料止 - L, 24)
    print(f"预训练：{len(起点池)} 个窗口 × {轮数} 轮")

    for 轮 in range(1, 轮数 + 1):
        模型.train()
        序 = rng.permutation(起点池)
        总, 计 = 0.0, 0
        for i in range(0, len(序), 批):
            起 = 序[i:i + 批]
            遮 = 随机遮罩(rng, len(起))
            输入, 目标 = 造批(x, 潮汐, 起, 遮)
            总 += 训练一步(模型, 优化, 输入, 目标, 遮) * len(起)
            计 += len(起)
        if 轮 % 3 == 0 or 轮 == 1:
            print(f"  轮 {轮:>2}  遮点重建损失 {总/计:.5f}")


# ============================================================
# 4. 微调：只挖一个固定 72 h 缺口，只用 N 天标注
# ============================================================

def 微调(模型, x, 潮汐, 标注止, 轮数=微调轮数, 批=32, 学习率=3e-4, 冻结=False):
    """
    冻结=True：把双向 LSTM 主干冻住，只训输出头。
    ★ 为什么要加这一档：小样本下全量微调会把预训练学到的东西"擦掉"（灾难性遗忘），
      实测就是这样——全量微调 0.21 m，而预训练零样本 0.16 m，越训越差。
      冻结主干是 few-shot 的标准解法之一。
    """
    import torch
    if 冻结:
        for p in 模型.lstm.parameters():
            p.requires_grad = False
    参数 = [p for p in 模型.parameters() if p.requires_grad]
    rng = np.random.default_rng(种子 + 7)
    优化 = torch.optim.Adam(参数, lr=学习率)
    起点池 = np.arange(0, max(1, 标注止 - L), 6)     # 标注少 → 步长 6 h，尽量多造样本
    最优, 最优轮 = 1e9, 0
    最好参数 = {k: v.clone() for k, v in 模型.state_dict().items()}

    for 轮 in range(1, 轮数 + 1):
        模型.train()
        序 = rng.permutation(起点池)
        总, 计 = 0.0, 0
        for i in range(0, len(序), 批):
            起 = 序[i:i + 批]
            遮 = np.zeros((len(起), L), dtype=bool)
            for j in range(len(起)):
                s = int(rng.integers(0, L - 缺口 + 1))
                遮[j, s:s + 缺口] = True
            输入, 目标 = 造批(x, 潮汐, 起, 遮)
            总 += 训练一步(模型, 优化, 输入, 目标, 遮) * len(起)
            计 += len(起)
        总 /= max(计, 1)
        if 总 < 最优:
            最优, 最优轮 = 总, 轮
            最好参数 = {k: v.clone() for k, v in 模型.state_dict().items()}

    模型.load_state_dict(最好参数)
    for p in 模型.parameters():                # 复原，免得影响下一次
        p.requires_grad = True
    return 最优, 最优轮


# ============================================================
# 5. 评估：固定测试集
# ============================================================

def 造测试集(x, 潮汐, te0, 个数=240, seed=11):
    rng = np.random.default_rng(seed)
    起 = rng.integers(te0, len(x) - L, 个数)
    遮 = np.zeros((个数, L), dtype=bool)
    for j in range(个数):
        s = int(rng.integers(0, L - 缺口 + 1))
        遮[j, s:s + 缺口] = True
    输入, 目标 = 造批(x, 潮汐, 起, 遮)
    return 输入, 目标, 遮, 起


def 评估(模型, 输入, 目标, 遮, mu, sd):
    import torch
    模型.eval()
    with torch.no_grad():
        出 = 模型(torch.from_numpy(输入)).numpy()
    预米 = 出 * sd + mu
    真米 = 目标 * sd + mu
    差 = (预米 - 真米)[遮]
    rmse = float(np.sqrt((差 ** 2).mean()))
    smape = float(np.mean(2 * np.abs(差) /
                          (np.abs(真米[遮]) + np.abs(预米[遮]) + 1e-9)) * 100)
    return rmse, smape


def main():
    np.random.seed(种子)
    import torch
    torch.manual_seed(种子)
    torch.set_num_threads(min(8, os.cpu_count() or 4))

    x, 潮汐, 掩码, te0, mu, sd = 载入()
    # 归一化到 0 均值 1 方差（潮汐用同一套尺度，保持物理含义）
    xn = (x - mu) / sd
    汐n = (潮汐 - mu) / sd

    输入测, 目标测, 遮测, 起测 = 造测试集(xn, 汐n, te0)
    真米 = 目标测 * sd + mu
    # 调和基线：缺口处直接用解析潮汐
    汐米 = np.stack([潮汐[s:s + L] for s in 起测])
    基差 = (汐米 - 真米)[遮测]
    基rmse = float(np.sqrt((基差 ** 2).mean()))
    基smape = float(np.mean(2 * np.abs(基差) / (np.abs(真米[遮测]) + np.abs(汐米[遮测]) + 1e-9)) * 100)
    print(f"\n参考线 · 解析潮汐直接填缺口：RMSE {基rmse:.4f} m，SMAPE {基smape:.2f}%")

    # ---- 预训练 ----
    print("\n=== 阶段一：掩码重建预训练（无标签）===")
    t0 = time.time()
    预训练模型 = 建模型()
    print(f"参数量 {sum(p.numel() for p in 预训练模型.parameters()):,}")
    预训练(预训练模型, xn, 汐n, te0)
    print(f"预训练耗时 {time.time()-t0:.1f} s")
    torch.save(预训练模型.state_dict(), 结果目录 / "预训练权重.pt")
    预rmse, 预smape = 评估(预训练模型, 输入测, 目标测, 遮测, mu, sd)
    print(f"预训练模型直接零样本补缺口：RMSE {预rmse:.4f} m，SMAPE {预smape:.2f}%")

    # ---- 主循环：N × 三种训练方式 ----
    表 = []
    for 天数 in 标注档:
        标注止 = 天数 * 24
        torch.manual_seed(种子)
        从头 = 建模型()
        _, 轮1 = 微调(从头, xn, 汐n, 标注止)
        r1, s1 = 评估(从头, 输入测, 目标测, 遮测, mu, sd)

        torch.manual_seed(种子)
        全量 = 建模型()
        全量.load_state_dict(torch.load(结果目录 / "预训练权重.pt"))
        _, 轮2 = 微调(全量, xn, 汐n, 标注止)
        r2, s2 = 评估(全量, 输入测, 目标测, 遮测, mu, sd)

        torch.manual_seed(种子)
        冻结 = 建模型()
        冻结.load_state_dict(torch.load(结果目录 / "预训练权重.pt"))
        _, 轮3 = 微调(冻结, xn, 汐n, 标注止, 轮数=30, 学习率=1e-3, 冻结=True)
        r3, s3 = 评估(冻结, 输入测, 目标测, 遮测, mu, sd)

        print(f"\n标注 {天数:>2} 天（{标注止} h，{len(np.arange(0, max(1, 标注止-L), 6))} 个训练窗）")
        print(f"  从头训            RMSE {r1:.4f} m  SMAPE {s1:5.2f}%  （最优轮 {轮1}）")
        print(f"  预训练+全量微调     RMSE {r2:.4f} m  SMAPE {s2:5.2f}%  （最优轮 {轮2}）")
        print(f"  预训练+冻结主干     RMSE {r3:.4f} m  SMAPE {s3:5.2f}%  （最优轮 {轮3}）")
        print(f"  相对从头训         全量 {(r1-r2)/r1*100:+.1f}% | 冻结 {(r1-r3)/r1*100:+.1f}%")
        表.append(dict(标注天数=天数, 从头RMSE=r1, 从头SMAPE=s1,
                       全量RMSE=r2, 全量SMAPE=s2, 冻结RMSE=r3, 冻结SMAPE=s3,
                       全量改善=(r1 - r2) / r1 * 100, 冻结改善=(r1 - r3) / r1 * 100))

        torch.save(冻结.state_dict(), 结果目录 / f"微调_{天数}天.pt")

    json.dump({"表": 表, "基线": dict(RMSE=基rmse, SMAPE=基smape),
               "预训练零样本": dict(RMSE=预rmse, SMAPE=预smape), "mu": mu, "sd": sd,
               "配置": dict(L=L, 缺口=缺口, 预训练轮数=预训练轮数, 微调轮数=微调轮数,
                           语料止=te0)},
              open(结果目录 / "自监督.json", "w"), indent=1, ensure_ascii=False)
    画图(表, dict(RMSE=基rmse, SMAPE=基smape), dict(RMSE=预rmse, SMAPE=预smape))
    print("\n已保存 results/自监督.json / 自监督.png")


def 画图(表, 基线, 零样本):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import rcParams

    rcParams["font.sans-serif"] = ["Heiti TC", "Songti SC", "Arial Unicode MS",
                                   "PingFang HK", "SimHei"]
    rcParams["axes.unicode_minus"] = False

    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.6), gridspec_kw=dict(wspace=0.26))

    x = [r["标注天数"] for r in 表]
    从 = [r["从头RMSE"] for r in 表]
    全 = [r["全量RMSE"] for r in 表]
    冻 = [r["冻结RMSE"] for r in 表]

    ax = axes[0]
    ax.plot(x, 从, "o-", color="#95a5a6", lw=1.8, ms=6, label="从头训（仅 N 天标注）")
    ax.plot(x, 全, "s-", color="#e67e22", lw=1.8, ms=6, label="预训练 + 全量微调")
    ax.plot(x, 冻, "^-", color="#e74c3c", lw=1.8, ms=6, label="预训练 + 冻结主干")
    ax.axhline(基线["RMSE"], color="#2980b9", ls="--", lw=1.2,
               label=f"解析潮汐直接填（{基线['RMSE']:.3f} m）")
    ax.axhline(零样本["RMSE"], color="#8e44ad", ls=":", lw=1.2,
               label=f"预训练零样本（{零样本['RMSE']:.3f} m）")
    ax.set_xscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{v}天" for v in x])
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlabel("可用标注量（few-shot 预算）")
    ax.set_ylabel("缺口 RMSE (m)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.2)
    ax.set_title("A 自监督预训练能省多少标注", fontsize=10)

    ax = axes[1]
    xx = np.arange(len(x))
    ax.bar(xx - 0.2, [r["全量改善"] for r in 表], 0.4, color="#e67e22",
           edgecolor="k", lw=0.4, label="全量微调 vs 从头")
    ax.bar(xx + 0.2, [r["冻结改善"] for r in 表], 0.4, color="#e74c3c",
           edgecolor="k", lw=0.4, label="冻结主干 vs 从头")
    for i, r in enumerate(表):
        ax.text(i - 0.2, r["全量改善"] + 1.5, f"{r['全量改善']:+.0f}", ha="center", fontsize=7)
        ax.text(i + 0.2, r["冻结改善"] + 1.5, f"{r['冻结改善']:+.0f}", ha="center", fontsize=7)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(xx)
    ax.set_xticklabels([f"{v}天" for v in x])
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlabel("可用标注量")
    ax.set_ylabel("RMSE 相对改善 (%)")
    ax.set_ylim(0, 100)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=7.2, loc="upper right")
    ax.set_title("B 预训练带来的改善（正=更好）", fontsize=10)

    fig.suptitle(f"掩码重建预训练 + 少样本微调（7 年潮位，补 {缺口} h 缺口）", fontsize=11.5)
    fig.savefig(结果目录 / "自监督.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
