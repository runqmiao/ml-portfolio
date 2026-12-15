# -*- coding: utf-8 -*-
"""
============================================================
Step 7：分解建模 —— 别让一个模型干两件相反的事
============================================================

【这一步在整条流水线里的位置】
  Step 6 的结论是：同一个滚动 LSTM，在 7 天以内吊打物理基线（0.233 vs 0.419），
  在 7 天以外被物理基线反杀（1.014 vs 0.532）。这不是"模型不行"，
  而是**任务被拆错了**：一个模型同时被要求做两件性质相反的事。

【本步要掌握的知识点】

  ★ 知识点 1：为什么"潮汐"和"残差"必须分开
      水位 = 天文潮 + 非潮残差
        ├─ 天文潮：天文引潮力驱动，**确定性、可外推任意长**
        │            —— 这是物理的强项，而且它根本不需要神经网络
        └─ 非潮残差：风暴增水 / 上游径流 / 气压效应，**随机、只能短期预测**
                     —— 这是神经网络的强项，但也只在几小时到几天内有效

      把两件事塞进一个自回归 LSTM，会得到什么？
        - 网络用"自己上一步的输出"去推下一步的潮汐 → 潮汐的相位和振幅会漂
          （Step 6 的图里，蓝线振幅越滚越不对，就是这个原因）
        - 网络同时在学不可预测的风暴 → 学不到，只好输出一个"平均的猜测"
      两件事互相拖累。

      反过来，**让调和分析负责潮汐，网络只负责残差**：
        - 潮汐由确定性函数外推，永远不漂，哪怕补 91 天
        - 残差的均值接近 0，网络即使滚出小误差，也只影响 0.4 m 量级，
          而且不会污染潮汐的相位

      ★ 这就是"物理信息"的价值：它不是"多加一个特征"，
        而是**把问题拆成两个各自可解的子问题**。

  ★ 知识点 2：残差 = 观测 − 调和潮汐，这一步本身就是特征工程
      注意：这不是随便减一个数。调和潮汐是 6 个分潮的最小二乘拟合，
      它精确对应"天文引潮力在这个站点的响应"，所以在残差里，
      潮汐的确定性部分被**物理地**剥掉了。
      你不需要神经网络去"发现" 12.42 小时的周期 —— 已经有人替你算好了。

      ★ 面试可以这么说：我不是拿网络去替代物理模型，而是
        「用物理模型处理确定性部分，用神经网络处理随机部分」，
        这属于 hybrid / physics-informed 的思路。

  ★ 知识点 3：这个做法必须声明的局限
      本步的调和分析是用**全序列**拟合的，因此它"看到了未来"（非因果）。
      这与 Step 3 的基线口径一致（大家都非因果，对比公平），
      但如果要部署成实时系统，必须改成"只用洞前历史拟合分潮"。
      那会牺牲一些精度（分潮系数估计得差一点），但可以做到。
      **这个取舍必须写进报告，不能装作不存在。**

  ★ 知识点 4：为什么残差用"独立"的标准化参数
      残差的量级（std ≈ 0.44 m）和原始水位（std ≈ 0.58 m）不一样。
      如果用原水位的 mu/sd 去标准化残差，输入会挤在很窄的范围里，
      网络学不到东西。**每一路信号用自己的统计量**，这是标准做法。

【本步产出】
  1. 残差模型训练结果
  2. 三方法对比：纯 LSTM / 调和分析 / 分解模型（长缺口 + 短缺口）
  3. 再算一次"误差随滞后增长"，检验漂移是否被治住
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
from src.baselines import 基线_调和分析
from src.models import 模型配置, 潮位LSTM, 统计参数量, 选择设备

随机种子 = 7
L = 336
批量 = 256
学习率 = 1e-3
轮数上限 = 20
耐心 = 4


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


def 造残差数据集(r_obs, 段起, 段止):
    """
    在 [段起, 段止) 范围内切残差窗口。

    ★ 与 Step 4 的区别：这里窗口里可能有 NaN（洞就在训练段里），
      含 NaN 的窗口必须整条丢掉 —— 模型的输入不能有空洞，
      不能"先填个 0 进去"，那会教出一个错误的模型。
    """
    W = sliding_window_view(r_obs, L)                 # (N-L+1, L)
    起 = 段起 + L                                     # 目标点最早
    止 = 段止 - 1 + 1
    下标 = np.arange(起, 止)
    if len(下标) == 0:
        return np.empty((0, L)), np.empty((0, 1))

    窗好 = ~np.isnan(W[下标 - L]).any(axis=1)          # 历史里没有 NaN
    标好 = ~np.isnan(r_obs[下标])                      # 目标点不是 NaN
    用 = 窗好 & 标好

    X = np.ascontiguousarray(W[下标[用] - L])
    y = r_obs[下标[用]].reshape(-1, 1)
    return X, y


def 训练(模型, 训载, 验载, 设备):
    损失函数 = nn.MSELoss()
    优化器 = torch.optim.Adam(模型.parameters(), lr=学习率)
    最优, 最优轮, 最优权重, 无改善 = float("inf"), 0, None, 0
    训史, 验史 = [], []

    for 轮 in range(1, 轮数上限 + 1):
        t0 = time.time()
        模型.train()
        累计 = 0.0
        for xb, yb in 训载:
            xb, yb = xb.to(设备), yb.to(设备)
            优化器.zero_grad()
            损失 = 损失函数(模型(xb), yb)
            损失.backward()
            优化器.step()
            累计 += 损失.item() * len(xb)
        训均 = 累计 / len(训载.dataset)

        模型.eval()
        累计 = 0.0
        with torch.no_grad():
            for xb, yb in 验载:
                xb, yb = xb.to(设备), yb.to(设备)
                累计 += 损失函数(模型(xb), yb).item() * len(xb)
        验均 = 累计 / len(验载.dataset)

        训史.append(训均)
        验史.append(验均)
        标记 = ""
        if 验均 < 最优:
            最优, 最优轮, 无改善 = 验均, 轮, 0
            最优权重 = copy.deepcopy(模型.state_dict())
            标记 = "  ← 新的最佳"
        else:
            无改善 += 1
        print(f"  第 {轮:>2} 轮  train {训均:.5f}  val {验均:.5f}"
              f"  ({time.time() - t0:.0f}s){标记}")
        if 无改善 >= 耐心:
            print(f"  → 连续 {耐心} 轮无改善，早停。")
            break

    模型.load_state_dict(最优权重)
    return 训史, 验史, 最优轮, 最优


def 滚动补全分解(模型, x_obs, 潮汐, r_obs, 起始, 长度, mu_r, sd_r, 设备):
    """
    分解版滚动补全：每一步的输出 = 调和潮汐（直接算） + 残差预测（网络滚）。

    ★ 注意区别：潮汐不需要滚 —— 它是 t 的确定性函数，直接查表/算出来。
      只有残差需要滚。这就是"漂移被限制在残差量级"的原因。
    """
    n = len(起始)
    最大长 = int(长度.max())
    结果 = np.full((n, 最大长), np.nan, dtype=np.float32)

    窗 = np.stack([r_obs[s - L:s] for s in 起始]).astype(np.float32)
    缓冲 = torch.from_numpy((窗 - mu_r) / sd_r)

    for t in range(最大长):
        活跃 = np.nonzero(长度 > t)[0]
        if 活跃.size == 0:
            break
        xb = 缓冲[活跃].unsqueeze(-1).to(设备)
        with torch.no_grad():
            预测 = 模型(xb).cpu().squeeze(-1)          # 标准化空间的残差
        残差 = 预测.numpy() * sd_r + mu_r               # 换回米
        潮 = 潮汐[起始[活跃] + t]                        # 确定性部分，直接取
        结果[活跃, t] = 潮 + 残差
        缓冲[活跃] = torch.cat([缓冲[活跃][:, 1:], 预测.unsqueeze(1)], dim=1)

    return 结果


def 展开(起始, 长度, 结果, 总长):
    全 = np.full(总长, np.nan)
    for k, (s, Lk) in enumerate(zip(起始, 长度)):
        全[s:s + Lk] = 结果[k, :Lk]
    return 全


def main():
    print("=" * 78)
    print("Step 7  分解建模：潮汐交给物理，残差交给网络")
    print("=" * 78)

    设备 = 选择设备()
    torch.manual_seed(随机种子)

    dz = np.load(OUTDIR / "缺损_长缺口.npz")
    t_arr, x_true, x_obs, mask = dz["time"], dz["x_true"], dz["x_obs"], dz["mask"]
    N = len(mask)

    # ---- 1. 分解 -----------------------------------------------------
    print("\n[1] 用 6 分潮拟合天文潮，然后取残差")
    潮汐 = 基线_调和分析(t_arr, x_obs)        # 全序列拟合（非因果，见文档）
    r_obs = x_obs - 潮汐                      # 残差：去掉确定性部分
    可 = ~np.isnan(r_obs)
    print(f"    残差 std = {np.std(r_obs[可]):.4f} m  "
          f"(原水位 std = {np.std(x_obs[可]):.4f} m)")
    print(f"    → 残差只占原始方差的一部分，剩下的才是网络要学的")

    # ---- 2. 按时间切分（同 Step 4 的纪律）-----------------------------
    b1 = int(np.searchsorted(t_arr, np.datetime64("2007-01-01")))
    b2 = int(np.searchsorted(t_arr, np.datetime64("2008-01-01")))
    print("\n[2] 按时间切分残差数据集（禁止随机切）")
    训X, 训y = 造残差数据集(r_obs, 0, b1)
    验X, 验y = 造残差数据集(r_obs, b1, b2)
    测X, 测y = 造残差数据集(r_obs, b2, N)
    print(f"    训练 {len(训X):,} / 验证 {len(验X):,} / 测试 {len(测X):,}"
          f"（含 NaN 的窗口已剔除）")

    # ---- 3. 残差自己的标准化参数（只用训练段）------------------------
    mu_r = float(训y.mean())
    sd_r = float(训y.std())
    print(f"    残差标准化: mu={mu_r:.4f}, sd={sd_r:.4f}（只用训练段算）")

    训X = ((训X - mu_r) / sd_r)[:, :, None].astype(np.float32)
    训y = ((训y - mu_r) / sd_r).astype(np.float32)
    验X = ((验X - mu_r) / sd_r)[:, :, None].astype(np.float32)
    验y = ((验y - mu_r) / sd_r).astype(np.float32)
    测X = ((测X - mu_r) / sd_r)[:, :, None].astype(np.float32)
    测y = ((测y - mu_r) / sd_r).astype(np.float32)

    训载 = DataLoader(TensorDataset(torch.from_numpy(训X), torch.from_numpy(训y)),
                     批量, shuffle=True, num_workers=0)
    验载 = DataLoader(TensorDataset(torch.from_numpy(验X), torch.from_numpy(验y)),
                     批量, shuffle=False, num_workers=0)

    # ---- 4. 训练残差模型 ---------------------------------------------
    配置 = 模型配置(输入特征=1, 隐藏维度=64, 层数=2, dropout=0.1, 输出维度=1)
    模型 = 潮位LSTM(配置).to(设备)
    权重路径 = OUTDIR / "分解模型权重.pt"

    if 权重路径.exists() and "--重训" not in sys.argv:
        ck = torch.load(权重路径, map_location="cpu", weights_only=False)
        模型.load_state_dict(ck["state_dict"])
        训史, 验史 = ck["训史"], ck["验史"]
        最优轮, 最优 = ck["最优轮"], ck["最优"]
        print(f"\n[3] 从 checkpoint 恢复（最佳第 {最优轮} 轮）")
    else:
        print(f"\n[3] 训练残差模型（{统计参数量(模型):,} 参数）")
        训史, 验史, 最优轮, 最优 = 训练(模型, 训载, 验载, 设备)
        torch.save({"state_dict": 模型.state_dict(),
                    "配置": dataclasses.asdict(配置),
                    "mu_r": mu_r, "sd_r": sd_r, "L": L,
                    "训史": 训史, "验史": 验史, "最优轮": 最优轮, "最优": 最优},
                   权重路径)
        print(f"    最佳第 {最优轮} 轮，验证 MSE {最优:.5f}"
              f"（≈ RMSE {np.sqrt(最优) * sd_r:.4f} m 残差）")

    # ---- 5. 补全对比 -------------------------------------------------
    段 = 找缺口段(mask)
    起始 = np.array([s for s, _ in 段])
    长度 = np.array([l for _, l in 段])

    print("\n[4] 长缺口滚动补全")
    t0 = time.time()
    补 = 滚动补全分解(模型, x_obs, 潮汐, r_obs, 起始, 长度, mu_r, sd_r, 设备)
    分解长 = 展开(起始, 长度, 补, N)
    print(f"    用时 {time.time() - t0:.1f}s")

    # 从 Step 6 取纯 LSTM 的结果，避免重复训一个模型
    旧 = np.load(OUTDIR / "训练结果.npz")
    纯LSTM长 = 旧["LSTM长"]

    print(f"\n{'方法':<26}{'RMSE(m)':>10}{'MAE(m)':>10}{'MAPE(%)':>10}{'R²':>9}")
    print("-" * 78)
    表 = {}
    for 名, 预 in [("① 调和分析（只看潮汐）", 潮汐),
                   ("② 纯 LSTM 滚动（Step 6）", 纯LSTM长),
                   ("③ 分解：潮汐 + 残差网络", 分解长)]:
        m = 评估(x_true, 预, mask)
        表[名] = m
        print(f"{名:<26}{m.rmse:>10.3f}{m.mae:>10.3f}{m.mape:>10.1f}{m.r2:>9.3f}")
    print("-" * 78)
    最好 = min(表.items(), key=lambda kv: kv[1].rmse)
    print(f"最优: {最好[0]}  (RMSE {最好[1].rmse:.3f} m)")

    # ---- 6. 滞后分桶：漂移治住了吗 -----------------------------------
    print("\n[5] 误差随滞后变化（对比 Step 6 的失败）")
    滞后, 真, 谐, 纯, 分 = [], [], [], [], []
    for s, Lk in 段:
        滞后.append(np.arange(1, Lk + 1))
        真.append(x_true[s:s + Lk])
        谐.append(潮汐[s:s + Lk])
        纯.append(纯LSTM长[s:s + Lk])
        分.append(分解长[s:s + Lk])
    滞后, 真, 谐, 纯, 分 = map(np.concatenate, (滞后, 真, 谐, 纯, 分))

    print(f"{'滞后范围':<16}{'点数':>7}{'调和':>9}{'纯LSTM':>10}{'分解':>9}"
          f"{'分解/纯':>10}")
    print("-" * 78)
    for a, b in [(1, 6), (7, 24), (25, 72), (73, 168), (169, 720), (721, 10 ** 9)]:
        选 = (滞后 >= a) & (滞后 <= b)
        if not 选.any():
            continue
        名 = f"{a}–{b} h" if b < 10 ** 9 else f"> {a} h"
        r谐 = np.sqrt(np.mean((谐[选] - 真[选]) ** 2))
        r纯 = np.sqrt(np.mean((纯[选] - 真[选]) ** 2))
        r分 = np.sqrt(np.mean((分[选] - 真[选]) ** 2))
        print(f"{名:<16}{选.sum():>7}{r谐:>9.3f}{r纯:>10.3f}{r分:>9.3f}"
              f"{r分 / r纯:>9.2f}×")
    print("-" * 78)

    # ---- 7. 短缺口也跑一遍 -------------------------------------------
    print("\n[6] 短缺口（6–144 h）")
    dz2 = np.load(OUTDIR / "缺损_短缺口.npz")
    t2, xt2, xo2, mk2 = dz2["time"], dz2["x_true"], dz2["x_obs"], dz2["mask"]
    潮2 = 基线_调和分析(t2, xo2, verbose=False)
    r2 = xo2 - 潮2
    段2 = 找缺口段(mk2)
    起2 = np.array([s for s, _ in 段2])
    长2 = np.array([l for _, l in 段2])
    有效 = 起2 >= L
    起2, 长2 = 起2[有效], 长2[有效]
    补2 = 滚动补全分解(模型, xo2, 潮2, r2, 起2, 长2, mu_r, sd_r, 设备)
    分解短 = 展开(起2, 长2, 补2, len(mk2))
    纯LSTM短 = 旧["LSTM短"]
    旧短t = 旧["短t"]

    print(f"\n{'方法':<26}{'RMSE(m)':>10}{'MAE(m)':>10}{'MAPE(%)':>10}{'R²':>9}")
    print("-" * 78)
    for 名, 预 in [("① 调和分析", 潮2),
                   ("② 纯 LSTM 滚动（Step 6）", 纯LSTM短),
                   ("③ 分解：潮汐 + 残差网络", 分解短)]:
        m = 评估(xt2, 预, mk2)
        print(f"{名:<26}{m.rmse:>10.3f}{m.mae:>10.3f}{m.mape:>10.1f}{m.r2:>9.3f}")

    # ---- 8. 存结果 + 画图 --------------------------------------------
    np.savez_compressed(OUTDIR / "分解结果.npz",
                        t=t_arr, x_true=x_true, mask=mask, 潮汐=潮汐,
                        分解长=分解长, 纯LSTM长=纯LSTM长,
                        训史=np.array(训史), 验史=np.array(验史), 最优轮=最优轮,
                        分解短=分解短, 短t=t2, 短真=xt2, 短mask=mk2, 潮短=潮2)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Arial Unicode MS"]
    plt.rcParams["axes.unicode_minus"] = False

    最长序 = int(np.argmax(长度))
    s, Lk = 段[最长序]
    tt = pd.to_datetime(pd.Series(t_arr))
    窗0, 窗1 = max(0, s - 72), min(N, s + Lk + 72)

    图, (上, 下) = plt.subplots(2, 1, figsize=(14, 9.5), layout="constrained")
    上.plot(tt[窗0:窗1], x_true[窗0:窗1], color="k", lw=0.8, label="真实值")
    上.plot(tt[窗0:窗1], 潮汐[窗0:窗1], color="#d62728", lw=1.0,
            label="① 调和分析")
    上.plot(tt[窗0:窗1], 纯LSTM长[窗0:窗1], color="#7f7f7f", lw=0.9,
            label="② 纯 LSTM（漂移）")
    上.plot(tt[窗0:窗1], 分解长[窗0:窗1], color="#1f77b4", lw=1.1,
            label="③ 分解模型")
    上.axvspan(tt[s], tt[s + Lk], color="orange", alpha=0.12)
    上.set_title(f"A  {Lk // 24} 天缺口全景：纯 LSTM 的振幅漂了，分解模型没有")
    上.set_ylabel("水位 (m)")
    上.legend(ncol=4, fontsize=9)

    下.plot(tt[s:s + 168], x_true[s:s + 168], color="k", lw=1.6,
            marker="o", ms=2.5, label="真实值")
    下.plot(tt[s:s + 168], 潮汐[s:s + 168], color="#d62728", lw=1.2, label="① 调和分析")
    下.plot(tt[s:s + 168], 分解长[s:s + 168], color="#1f77b4", lw=1.3, label="③ 分解模型")
    下.set_title("B  缺口前 7 天放大：潮汐由物理提供，网络只补残差")
    下.set_ylabel("水位 (m)")
    下.set_xlabel("时间")
    下.legend(ncol=3, fontsize=9)
    图.savefig(BASE / "分解建模对比.png", dpi=140)
    print(f"\n已保存: {(OUTDIR / '分解结果.npz').relative_to(BASE.parent)} 与 分解建模对比.png")

    print("\n" + "=" * 78)
    print("Step 7 完成。下一步: step8_验收.py —— 用 Sthelen 的 264h 真实缺口验收 + 打包")
    print("=" * 78)


if __name__ == "__main__":
    main()
