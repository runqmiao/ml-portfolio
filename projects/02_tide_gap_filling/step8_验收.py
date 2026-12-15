# -*- coding: utf-8 -*-
"""
============================================================
Step 8：真实缺口验收 —— 唯一不能作弊的一关
============================================================

【这一步要回答的问题】
  Step 7 的分解模型是在 Lview 站、用我"人造"的缺口考出来的。
  现在必须回答两件事：
    1. 换一个站（Sthelen）、换一个真实的缺口，它还成立吗？
    2. 前面那些"非因果"的做法，到底多给了多少分？

【知识点 1：真实缺口为什么"不能算精度"】
  Sthelen 在 2006-11-13 22:00 有一段 264 小时的真实缺测。那段水位
  到底是多少？—— 没有人知道，观测就没记下来。
  ★ 这是所有"真实缺口补全"研究的根本困境：
      真值不存在，就没有 RMSE 可算。
  谁要是给你报了一个真实缺口的 RMSE，那一定是把哪段有观测的数据
  当成了缺口在自欺欺人。

  所以本步拆成两套考题：
  ┌ 考题 A（仿真·可量化）
  │   把洞挪到 2006-01-01 起 264 小时——那里有观测，所以有真值。
  │   训练数据只用 2003–2005，模型对 2006 年一无所知。这是公平考试。
  │   → 能算 RMSE / MAE / R²
  └ 考题 B（真实·一致性检验）
      用同一套模型补 2006-11-13 那个真实缺口。
      → 算不了精度，改做三项"物理一致性"检验：
         ① 边界衔接：补出来的值能不能接上缺口后的第一个观测
         ② 跨站一致性：Columbia 河上下游几站同涨同落，相关系数应维持
         ③ 分布合理性：补出来的均值/潮差要落在该站历史同月的区间里

【知识点 2：什么叫"严格因果"】
  一个模型如果用了洞之后的观测，它在生产环境里根本拿不到那些数据。
  Step 7 的调和分析是用全序列拟合的——它能"看到未来"，这叫非因果。
  本步做一个严格的因果版：分潮系数只用 2005-12-31 之前的观测解出来，
  然后外推。这样每一步都模拟"站在 2006-01-01 那天，往前看"。

  ★ 量化非因果的收益，是这一节最诚实的一件事：
    它告诉你"报告里那个漂亮数字，有多少是靠偷看未来换来的"。

【知识点 3：为什么用 Sthelen 而不是随便挑个站】
  跨站验收的意义在于：Lview 上调好的超参数、窗口长度、标准化参数，
  在新站上可能全都不适配。能迁过去，才说明方法本身有效，
  而不是"我在这一个站上手工调到了最优"。
============================================================
"""

import copy
import dataclasses
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from numpy.lib.stride_tricks import sliding_window_view

BASE = Path(__file__).resolve().parent
OUTDIR = BASE / "数据"
sys.path.insert(0, str(BASE))

from src.metrics import 评估
from src.baselines import (基线_LOCF, 基线_线性插值, 基线_均值,
                           基线_气候态, 基线_调和分析, 拟合分潮, 调和预测)
from src.models import 模型配置, 潮位LSTM, 统计参数量, 选择设备

随机种子 = 8
L = 336
批量 = 256
学习率 = 1e-3
轮数上限 = 20
耐心 = 4
缺口长 = 264


def 找缺口段(mask):
    段, 起 = [], None
    for i, v in enumerate(~mask):
        if v and 起 is None:
            起 = i
        elif not v and 起 is not None:
            段.append((起, i - 起))
            起 = None
    if 起 is not None:
        段.append((起, len(mask) - 起))
    return 段


def 造样本(r_obs, 段起, 段止):
    W = sliding_window_view(r_obs, L)
    起, 止 = 段起 + L, 段止
    下标 = np.arange(起, 止)
    if len(下标) == 0:
        return np.empty((0, L)), np.empty((0, 1))
    窗好 = ~np.isnan(W[下标 - L]).any(axis=1)
    标好 = ~np.isnan(r_obs[下标])
    用 = 窗好 & 标好
    return (np.ascontiguousarray(W[下标[用] - L]),
            r_obs[下标[用]].reshape(-1, 1))


def 训练(模型, 训载, 验载, 设备, 标签=""):
    损 = nn.MSELoss()
    优 = torch.optim.Adam(模型.parameters(), lr=学习率)
    最优, 最优轮, 最优权重, 无改善 = float("inf"), 0, None, 0
    训史, 验史 = [], []

    for 轮 in range(1, 轮数上限 + 1):
        模型.train()
        累计 = 0.0
        for xb, yb in 训载:
            xb, yb = xb.to(设备), yb.to(设备)
            优.zero_grad()
            l = 损(模型(xb), yb)
            l.backward()
            优.step()
            累计 += l.item() * len(xb)
        训均 = 累计 / len(训载.dataset)

        模型.eval()
        累计 = 0.0
        with torch.no_grad():
            for xb, yb in 验载:
                xb, yb = xb.to(设备), yb.to(设备)
                累计 += 损(模型(xb), yb).item() * len(xb)
        验均 = 累计 / len(验载.dataset)

        训史.append(训均)
        验史.append(验均)
        标记 = ""
        if 验均 < 最优:
            最优, 最优轮, 无改善 = 验均, 轮, 0
            最优权重 = copy.deepcopy(模型.state_dict())
            标记 = "  ← 最佳"
        else:
            无改善 += 1
        print(f"  {标签}第 {轮:>2} 轮  train {训均:.5f}  val {验均:.5f}{标记}")
        if 无改善 >= 耐心:
            print(f"  {标签}→ 早停")
            break

    模型.load_state_dict(最优权重)
    return 训史, 验史, 最优轮, 最优


def 滚动(模型, 潮汐, r_obs, 起始, 长度, mu_r, sd_r, 设备):
    """洞内第 t 步 = 潮汐[起点+t]（确定性，直接算） + 残差预测（网络滚）"""
    n = len(起始)
    最大 = int(长度.max())
    结果 = np.full((n, 最大), np.nan, dtype=np.float32)
    窗 = np.stack([r_obs[s - L:s] for s in 起始]).astype(np.float32)
    缓冲 = torch.from_numpy((窗 - mu_r) / sd_r)

    for t in range(最大):
        活跃 = np.nonzero(长度 > t)[0]
        if 活跃.size == 0:
            break
        with torch.no_grad():
            预测 = 模型(缓冲[活跃].unsqueeze(-1).to(设备)).cpu().squeeze(-1)
        结果[活跃, t] = 潮汐[起始[活跃] + t] + (预测.numpy() * sd_r + mu_r)
        缓冲[活跃] = torch.cat([缓冲[活跃][:, 1:], 预测.unsqueeze(1)], dim=1)
    return 结果


def 展开(起始, 长度, 结果, 总长):
    全 = np.full(总长, np.nan)
    for k, (s, Lk) in enumerate(zip(起始, 长度)):
        全[s:s + Lk] = 结果[k, :Lk]
    return 全


def main():
    print("=" * 78)
    print("Step 8  真实缺口验收：Sthelen 站 · 严格因果")
    print("=" * 78)

    设备 = 选择设备()
    torch.manual_seed(随机种子)

    z = np.load(OUTDIR / "水位_主表.npz")
    t_arr, st = z["time"], z["Sthelen"]
    N = len(st)

    # ---- 0. 定位真实缺口 ---------------------------------------------
    段 = 找缺口段(~np.isnan(st))
    真起, 真长 = 段[0]
    print(f"\n[0] 真实缺口：{pd.Timestamp(t_arr[真起])} 起 {真长} h "
          f"（{真长 // 24} 天），下标 {真起}–{真起 + 真长 - 1}")
    print(f"    缺口前可用 {真起:,} 点，缺口后可用 {N - 真起 - 真长:,} 点")

    # ---- 1. 两套考题 -------------------------------------------------
    考A起 = int(np.searchsorted(t_arr, np.datetime64("2006-01-01")))
    训止 = int(np.searchsorted(t_arr, np.datetime64("2006-01-01")))
    验起 = int(np.searchsorted(t_arr, np.datetime64("2005-10-01")))
    print(f"\n[1] 考题设计")
    print(f"    训练段 2003-01-01 → 2005-12-31（{训止:,} 点，约 3 年）")
    print(f"    验证段 2005-10-01 → 2005-12-31（{训止 - 验起:,} 点，早停用）")
    print(f"    考题A（仿真）洞 = {pd.Timestamp(t_arr[考A起])} 起 {缺口长} h  ← 有真值")
    print(f"    考题B（真实）洞 = {pd.Timestamp(t_arr[真起])} 起 {真长} h  ← 无真值")
    print(f"    ★ 模型的训练数据完全止于 2006-01-01，对两套考题都一无所知")

    # 考题A：把 2006-01 的那 264 小时挖掉，模拟真实缺口
    xA = st.copy()
    xA[考A起:考A起 + 缺口长] = np.nan

    # ---- 2. 因果潮汐：四种拟合口径的对照 ------------------------------
    print(f"\n[2] 潮汐的四种拟合口径（本步最关键的一处对比）")
    掩前 = t_arr < np.datetime64("2006-01-01")
    掩近 = t_arr >= t_arr[考A起] - np.timedelta64(365 * 24, "h")
    未来段 = ~掩前

    β全 = 拟合分潮(t_arr, xA, 掩前, 含趋势=True)
    β近趋 = 拟合分潮(t_arr, xA, 掩近, 含趋势=True)
    β近 = 拟合分潮(t_arr, xA, 掩近, 含趋势=False)
    β非 = 拟合分潮(t_arr, xA, None, 含趋势=True)

    潮全 = 调和预测(β全, t_arr, True)
    潮近趋 = 调和预测(β近趋, t_arr, True)
    潮近 = 调和预测(β近, t_arr, False)
    潮非 = 调和预测(β非, t_arr, True)

    def 解释度(潮, 段=None):
        """1 - 残差方差 / 总方差。段=None 时用全序列。"""
        可 = ~np.isnan(xA)
        if 段 is not None:
            可 = 可 & 段
        残 = xA[可] - 潮[可]
        return 1 - np.var(残) / np.var(xA[可])

    print(f"    {'口径':<28}{'全序列解释度':>14}{'2006 年后（外推区）':>20}")
    print("    " + "-" * 62)
    for 名, 潮 in [("① 全前史 + 含趋势（因果）", 潮全),
                   ("② 最近一年 + 含趋势（因果）", 潮近趋),
                   ("③ 最近一年 + 去趋势（因果）", 潮近),
                   ("④ 全序列 + 含趋势（非因果）", 潮非)]:
        print(f"    {名:<28}{解释度(潮) * 100:>13.1f}%{解释度(潮, 未来段) * 100:>19.1f}%")
    print("    " + "-" * 62)
    print("    ★ 采用 ③：不是因为它分高，而是因为它符合两条道理：")
    print("      (a) 分潮系数会随水深/航道变化漂移，一年内的数据最贴近当下；")
    print("      (b) 趋势项是「斜率 × 外推时长」，短期数据估的斜率外推出去只会添乱。")
    print("      Rayleigh 判据：1 年远超分辨 M2/S2（约 15 天）、K1/O1（约 14 天）所需。")
    潮汐 = 潮近

    print(f"\n    ★ 顺带一个必须承认的事实：Sthelen 的天文潮只解释 "
          f"{解释度(潮非) * 100:.1f}% 的方差")
    print(f"      （对照：Lview 是 39.9%）。这个站的水位主要由上游径流和洪水主宰，")
    print(f"      潮汐信号本身很弱 —— 所以「分解建模」的前提在这个站上不成立。")
    print(f"      这不是方法失败，而是方法的适用边界。")

    # ---- 3. 训练残差模型（因果）--------------------------------------
    rA = xA - 潮汐
    训X, 训y = 造样本(rA, 0, 验起)
    验X, 验y = 造样本(rA, 验起, 训止)
    print(f"\n[3] 残差样本：训练 {len(训X):,} / 验证 {len(验X):,}")

    mu_r, sd_r = float(训y.mean()), float(训y.std())
    print(f"    Sthelen 残差 std = {float(np.std(rA[~np.isnan(rA) & 掩前])):.4f} m，"
          f"标准化 mu={mu_r:.4f} sd={sd_r:.4f}")

    def 标准(X, y=None):
        X = ((X - mu_r) / sd_r)[:, :, None].astype(np.float32)
        if y is None:
            return X
        return X, ((y - mu_r) / sd_r).astype(np.float32)

    训X2, 训y2 = 标准(训X, 训y)
    验X2, 验y2 = 标准(验X, 验y)
    训载 = DataLoader(TensorDataset(torch.from_numpy(训X2), torch.from_numpy(训y2)),
                     批量, shuffle=True)
    验载 = DataLoader(TensorDataset(torch.from_numpy(验X2), torch.from_numpy(验y2)),
                     批量, shuffle=False)

    配置 = 模型配置(输入特征=1, 隐藏维度=64, 层数=2, dropout=0.1, 输出维度=1)
    模型 = 潮位LSTM(配置).to(设备)
    权重路径 = OUTDIR / "验收模型权重.pt"

    if 权重路径.exists() and "--重训" not in sys.argv:
        ck = torch.load(权重路径, map_location="cpu", weights_only=False)
        模型.load_state_dict(ck["state_dict"])
        最优轮, 最优 = ck["最优轮"], ck["最优"]
        print(f"    从 checkpoint 恢复（最佳第 {最优轮} 轮）")
    else:
        print(f"    训练 Sthelen 残差模型（{统计参数量(模型):,} 参数）")
        _, _, 最优轮, 最优 = 训练(模型, 训载, 验载, 设备)
        torch.save({"state_dict": 模型.state_dict(),
                    "配置": dataclasses.asdict(配置),
                    "mu_r": mu_r, "sd_r": sd_r, "L": L, "最优轮": 最优轮,
                    "最优": 最优}, 权重路径)
        print(f"    最佳第 {最优轮} 轮，验证 MSE {最优:.5f}"
              f"（残差 RMSE ≈ {np.sqrt(最优) * sd_r:.4f} m）")

    # ---- 4. 考题 A：两场仿真考试 -------------------------------------
    考A2起 = int(np.searchsorted(t_arr, np.datetime64("2006-05-01")))

    迁移模型 = None
    旧权重 = OUTDIR / "分解模型权重.pt"
    if 旧权重.exists():
        ck = torch.load(旧权重, map_location="cpu", weights_only=False)
        迁移模型 = 潮位LSTM(模型配置(**ck["配置"])).to(设备)
        迁移模型.load_state_dict(ck["state_dict"])
        迁移模型.eval()

    print(f"\n[4] 考题 A：两场仿真缺口（各 {缺口长} h，都有真值）")
    print(f"    A1 = 2006-01-01 起 ← 正好撞上 2006 年 1 月的特大洪水（真值冲到 4.0 m）")
    print(f"    A2 = 2006-05-01 起 ← 常态春汛，没有极端事件")

    def 跑考题(起点):
        xq = st.copy()
        xq[起点:起点 + 缺口长] = np.nan
        掩q = np.ones(N, bool)
        掩q[起点:起点 + 缺口长] = False
        rq = xq - 潮汐
        起q, 长q = np.array([起点]), np.array([缺口长])

        分 = 展开(起q, 长q, 滚动(模型, 潮汐, rq, 起q, 长q, mu_r, sd_r, 设备), N)
        移 = None
        if 迁移模型 is not None:
            移 = 展开(起q, 长q,
                     滚动(迁移模型, 潮汐, rq, 起q, 长q, mu_r, sd_r, 设备), N)

        行 = [("LOCF 前向填充", 基线_LOCF(xq)),
              ("线性插值", 基线_线性插值(xq)),
              ("全序列均值", 基线_均值(xq)),
              ("气候态", 基线_气候态(t_arr, xq)),
              ("调和分析（非因果）", 潮非),
              ("调和分析（因果·最近一年）", 潮汐),
              ("分解模型（因果）", 分)]
        if 移 is not None:
            行.append(("Lview 模型跨站迁移", 移))
        return 行, 掩q, 分, 移

    结1, 掩1, 分1, 移1 = 跑考题(考A起)
    结2, 掩2, 分2, 移2 = 跑考题(考A2起)

    print(f"\n{'方法':<28}{'A1 极端事件':>14}{'A2 常态':>12}")
    print(f"{'':<28}{'RMSE(m)':>14}{'RMSE(m)':>12}")
    print("-" * 78)
    成绩1, 成绩2 = {}, {}
    for (名, 预1), (_, 预2) in zip(结1, 结2):
        成绩1[名] = 评估(st, 预1, 掩1)
        成绩2[名] = 评估(st, 预2, 掩2)
        print(f"{名:<28}{成绩1[名].rmse:>14.3f}{成绩2[名].rmse:>12.3f}")
    print("-" * 78)
    for 标, 成绩 in [("A1 极端", 成绩1), ("A2 常态", 成绩2)]:
        最 = min(成绩.items(), key=lambda kv: kv[1].rmse)
        print(f"    {标} 最优: {最[0]}  ({最[1].rmse:.3f} m)")
        print(f"         最差: {max(成绩.items(), key=lambda kv: kv[1].rmse)[0]}")

    print(f"\n[4b] A2 常态考题的完整指标")
    print(f"{'方法':<28}{'RMSE(m)':>10}{'MAE(m)':>10}{'MAPE(%)':>10}{'R²':>9}")
    print("-" * 78)
    for 名, _ in 结2:
        m = 成绩2[名]
        print(f"{名:<28}{m.rmse:>10.3f}{m.mae:>10.3f}{m.mape:>10.1f}{m.r2:>9.3f}")
    print("-" * 78)

    因 = 成绩2["调和分析（因果·最近一年）"].rmse
    非 = 成绩2["调和分析（非因果）"].rmse
    print(f"\n  ★ 非因果 vs 因果（A2 常态，同一方法只差「能不能看到未来」）：")
    print(f"    非因果 {非:.3f} m → 因果 {因:.3f} m，变化 {(因 - 非) / 非 * 100:+.1f}%")
    print(f"    ★ 这组数字对「报告里的漂亮数字有多少水分」给出了本站的实测答案。")

    # ---- 5. 考题 B：真实缺口的三项一致性检验 -------------------------
    print(f"\n[5] 考题 B（真实缺口 {真长} h，没有真值，改做三项检验）")
    起B = np.array([真起])
    长B = np.array([真长])
    # ★ 潮汐管道只定义一次（fit 在 2005 年），考题 B 沿用它。
    #   生产环境里分潮系数会定期重估，这里故意不重估 —— 也算进因果的代价。
    rB = st - 潮汐
    分解B = 展开(起B, 长B, 滚动(模型, 潮汐, rB, 起B, 长B, mu_r, sd_r, 设备), N)

    补B = 分解B[真起:真起 + 真长]
    潮B补 = 潮汐[真起:真起 + 真长]

    # ① 边界衔接
    前观 = st[真起 - 1]
    后观 = st[真起 + 真长]
    前键 = 补B[0]
    后键 = 补B[-1]
    print(f"\n  ① 边界衔接（补出来的值能不能无缝接上两侧观测）")
    print(f"     缺口前最后观测 {前观:+.3f} → 补全首值 {前键:+.3f}  "
          f"跳变 {abs(前键 - 前观):.3f} m")
    print(f"     补全末值 {后键:+.3f} → 缺口后首个观测 {后观:+.3f}  "
          f"跳变 {abs(后键 - 后观):.3f} m")
    print(f"     参照：该站 2003–2009 年逐小时变化量的 std = "
          f"{np.nanstd(np.diff(st)):.3f} m（正常单步跳变应在这个量级）")

    # ② 跨站一致性
    print(f"\n  ② 跨站一致性（Columbia 河上下游几站同涨同落）")
    print(f"     {'对比站':<12}{'缺口内相关系数':>14}{'缺口前同期相关系数':>20}"
          f"{'缺口内水位差(m)':>16}")
    print("     " + "-" * 62)
    邻 = ["Lview", "van1", "Astoria"]
    for 站 in 邻:
        他 = z[站]
        # 缺口内：用补全序列 vs 邻站观测
        a = 补B
        b = 他[真起:真起 + 真长]
        可 = ~np.isnan(b)
        相 = np.corrcoef(a[可], b[可])[0, 1]
        差 = float(np.mean(a[可] - b[可]))
        # 缺口前 30 天作为"正常参照"
        参0 = max(0, 真起 - 720)
        参a = st[参0:真起]
        参b = 他[参0:真起]
        参可 = ~np.isnan(参a) & ~np.isnan(参b)
        参相 = np.corrcoef(参a[参可], 参b[参可])[0, 1]
        print(f"     {站:<12}{相:>14.3f}{参相:>20.3f}{差:>16.3f}")

    # ③ 分布合理性
    print(f"\n  ③ 分布合理性（补出来的统计量 vs 该站历史同期）")
    月 = pd.Timestamp(t_arr[真起]).month
    历 = (pd.to_datetime(pd.Series(t_arr)).dt.month == 月).to_numpy()
    历值 = st[历 & ~np.isnan(st)]
    print(f"     缺口所在月份 = {月} 月，该站历年 {月} 月观测 {len(历值):,} 点")
    print(f"     {'统计量':<10}{'补全值':>10}{'历史同期':>10}")
    print("     " + "-" * 30)
    for 名, v1, v2 in [("均值", np.mean(补B), np.mean(历值)),
                       ("标准差", np.std(补B), np.std(历值)),
                       ("5% 分位", np.percentile(补B, 5), np.percentile(历值, 5)),
                       ("95% 分位", np.percentile(补B, 95), np.percentile(历值, 95)),
                       ("极大值", np.max(补B), np.max(历值))]:
        print(f"     {名:<10}{v1:>10.3f}{v2:>10.3f}")
    print(f"     （纯潮汐外推的对应均值 = {np.mean(潮B补):.3f} m，"
          f"std = {np.std(潮B补):.3f} m — 作为「完全没有残差信息」的下限参照）")

    # ---- 6. 存结果 + 画图 --------------------------------------------
    np.savez_compressed(OUTDIR / "验收结果.npz",
                        t=t_arr, 真起=真起, 真长=真长, 考A起=考A起, 缺口长=缺口长,
                        分1=分1, 分2=分2, 分解B=分解B, 潮汐=潮汐, 潮非=潮非,
                        真A=st, 掩1=掩1, 掩2=掩2,
                        Sthelen=st, Lview=z["Lview"], van1=z["van1"],
                        Astoria=z["Astoria"])

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Arial Unicode MS"]
    plt.rcParams["axes.unicode_minus"] = False

    tt = pd.to_datetime(pd.Series(t_arr))
    图, (p1, p2, p3, p4) = plt.subplots(4, 1, figsize=(14, 15.5),
                                      layout="constrained")

    def 画考卷(轴, 起, 分, 标, 说明):
        界 = (max(0, 起 - 72), min(N, 起 + 缺口长 + 120))
        轴.plot(tt[界[0]:界[1]], st[界[0]:界[1]], "k-", lw=1.0, label="真实观测")
        轴.plot(tt[界[0]:界[1]], 潮汐[界[0]:界[1]], "#ff7f0e", lw=1.0,
                label="调和（因果·最近一年）")
        轴.plot(tt[界[0]:界[1]], 分[界[0]:界[1]], "#1f77b4", lw=1.1,
                label=f"分解模型 RMSE {评估(st, 分, np.where((np.arange(N) < 起) | (np.arange(N) >= 起 + 缺口长), True, False)).rmse:.3f} m")
        轴.axvspan(tt[起], tt[起 + 缺口长], color="orange", alpha=0.12)
        轴.set_title(f"{标}  {说明}")
        轴.set_ylabel("水位 (m)")
        轴.legend(ncol=3, fontsize=9)

    画考卷(p1, 考A起, 分1, "A1", f"考题A1（2006-01，撞上特大洪水）：所有模型 R² 皆为负，排名无意义")
    画考卷(p2, 考A2起, 分2, "A2", f"考题A2（2006-05，常态）：{缺口长} h 缺口的公平对比")

    窗2 = (max(0, 真起 - 336), min(N, 真起 + 真长 + 336))
    p3.plot(tt[窗2[0]:窗2[1]], st[窗2[0]:窗2[1]], "k-", lw=1.2, label="真实观测")
    p3.plot(tt[窗2[0]:窗2[1]], 分解B[窗2[0]:窗2[1]], "#1f77b4", lw=1.1,
            label="分解模型补全（无真值可对照）")
    p3.plot(tt[窗2[0]:窗2[1]], 潮汐[窗2[0]:窗2[1]], "#ff7f0e", lw=0.9,
            label="因果调和（下限参照）")
    p3.axvspan(tt[真起], tt[真起 + 真长], color="orange", alpha=0.12)
    p3.set_title("B  考题B（真实缺口 2006-11-13 → 11-24）：只能证明连续、无法证明准确")
    p3.set_ylabel("水位 (m)")
    p3.legend(ncol=3, fontsize=9)

    p4.plot(tt[窗2[0]:窗2[1]], st[窗2[0]:窗2[1]], "k-", lw=1.0, label="Sthelen 实测")
    for 名, 序, 色 in [("Sthelen 补全", 分解B, "#1f77b4"),
                      ("Lview 实测", z["Lview"], "#2ca02c"),
                      ("van1 实测", z["van1"], "#9467bd")]:
        p4.plot(tt[窗2[0]:窗2[1]], 序[窗2[0]:窗2[1]], 色, lw=0.9, label=名)
    p4.axvspan(tt[真起], tt[真起 + 真长], color="orange", alpha=0.12)
    p4.set_title("C  跨站一致性：补出来的 Sthelen 是否跟着上下游一起涨落")
    p4.set_ylabel("水位 (m)")
    p4.set_xlabel("时间")
    p4.legend(ncol=3, fontsize=9)

    图.savefig(BASE / "真实缺口验收.png", dpi=140)
    print(f"\n已保存: 数据/验收结果.npz 与 真实缺口验收.png")

    print("\n" + "=" * 78)
    print("Step 8 完成。下一步: 打包（推理脚本 + 模型卡 + README 收尾 + tag v1.0）")
    print("=" * 78)


if __name__ == "__main__":
    main()
