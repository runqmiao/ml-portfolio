# -*- coding: utf-8 -*-
"""
============================================================
Step 9：整块输出 —— 一次性吐出整段缺口，而不是一步一步滚
============================================================

【这一步要解决的问题（请先回看 Step 6 的结论）】
  Step 6 的数字是：短缺口 RMSE 0.233（吊打所有物理基线），
  长缺口 RMSE 1.014（R² = −1.53，输给一条最小二乘的公式）。
  同一套模型、同一份训练数据，只因为缺口长度不同，结局天差地别。

  当时的诊断是 exposure bias：
    训练时模型看到的每一格历史都是【真实观测】，
    推理时第 2 步的输入里有第 1 步的【预测值】（可能是错的），
    第 3 步在错的输入上预测……滚 2184 步，误差被复利式放大。

  ★ 最直接的解法就是：**别滚了**。
    让模型一次前向就输出 [h, h+1, ..., h+H−1] 全部 H 个值，
    推理时不给它任何"自己刚编出来的数"，只给真实历史。

【这一步要掌握的知识点】

  ★ 知识点 1：两种多步预测范式的名字
      Recursive / autoregressive（递归式）：一步一滚 —— Step 6/7 用的
      Direct multi-horizon（直接多步）：一次输出整段 —— 本步用的
    第三种是 Seq2Seq（编码器读完 → 解码器逐步生成），介于两者之间。

  ★ 知识点 2：为什么"整块输出"不会漂
      递归式：第 t 步的误差 → 进入第 t+1 步的输入 → 变成 t+1 的误差 → …
      整块式：2184 个输出全部由同一份真实历史并行算出，彼此独立。
      所以整块式的最坏情况也只是"残差一律预测成 0"，
      此时补全结果 = 纯调和潮汐 = Step 3 的 0.532 m。
      **这是一个理论上的保底：整块模型不会比纯物理基线差太多。**
      而递归式的最坏情况是无穷发散（R² 可以是任意大的负数）。

  ★ 知识点 3：整块输出的代价
      1) 输出层变大：Linear(64 → 2184) = 64×2184 = 139,776 个参数
      2) 学习更"平均"：只能给一个"最可能的整段"，无法逐步微调；
         所以它在极短缺口上会略微不如递归式
      3) 训练样本变少：要求"历史 L 步 + 未来 H 步"全部无缺测，
         长 H 会砍掉很多样本（下面会打印给你看）

  ★ 知识点 4：为什么仍然要做"潮汐分解"
      整块输出治的是"漂移"，不是"学不会"。
      残差（去掉天文潮之后的部分）才是网络该学的东西，
      潮汐交给解析式外推。两步合起来才是完整方案。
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

BASE = Path(__file__).resolve().parent
OUTDIR = BASE / "数据"
sys.path.insert(0, str(BASE))

from src.metrics import 评估
from src.baselines import 基线_调和分析
from src.models import 模型配置, 潮位LSTM, 统计参数量, 选择设备

随机种子 = 9
L = 336                 # 历史窗口：14 天 ≈ 27 个潮周期
H_MAX = 2184            # 最大输出长度：91 天（覆盖最长的一段缺口）
批量 = 128
学习率 = 1e-3
轮数上限 = 15
耐心 = 3
采样步长 = 2            # 训练样本隔一个取一个，控制内存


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


def 造块样本(通道, 段起, 段止, 步长=1):
    """
    造「输入窗口 → 整段未来」的样本。

    ★ 关键技巧：怎么快速判断"这段窗口里一个缺测都没有"？
      不要用循环 + np.isnan().any()（上万次 × 2500 长度，慢得离谱）。
      用**前缀和**：把 NaN 记成 1，做一次 cumsum，
      那么区间 [a, b) 的缺失数 = cs[b] − cs[a]。O(1) 判断，完全向量化。
      这是处理"滑动窗口有效性"的标准手段。
    """
    坏 = np.zeros(len(通道[0]), dtype=np.int32)
    for r in 通道:
        坏 += np.isnan(r).astype(np.int32)
    cs = np.concatenate([[0], np.cumsum(坏)])

    起 = 段起 + L
    止 = 段止 - H_MAX + 1                 # 未来 H_MAX 步必须落在段内
    if 止 <= 起:
        return np.empty((0, L, len(通道))), np.empty((0, H_MAX))
    下标 = np.arange(起, 止, 步长)

    窗坏 = cs[下标 + H_MAX] - cs[下标 - L]
    用 = 窗坏 == 0

    X = np.stack([np.stack([r[i - L:i] for r in 通道], axis=-1) for i in 下标[用]])
    Y = np.stack([通道[0][i:i + H_MAX] for i in 下标[用]])
    return X.astype(np.float32), Y.astype(np.float32)


def 训练(模型, 训载, 验载, 设备):
    损 = nn.MSELoss()
    优 = torch.optim.Adam(模型.parameters(), lr=学习率)
    最优, 最优轮, 最优权重, 无改善 = float("inf"), 0, None, 0
    训史, 验史 = [], []

    for 轮 in range(1, 轮数上限 + 1):
        t0 = time.time()
        模型.train()
        累计 = 0.0
        for xb, yb in 训载:
            xb, yb = xb.to(设备), yb.to(设备)
            优.zero_grad()
            l = 损(模型(xb), yb)
            l.backward()
            # 整块输出时输出层梯度很大，不裁剪容易一步炸掉
            nn.utils.clip_grad_norm_(模型.parameters(), 1.0)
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
        print(f"  第 {轮:>2} 轮  train {训均:.5f}  val {验均:.5f}"
              f"  ({time.time() - t0:.0f}s){标记}")
        if 无改善 >= 耐心:
            print("  → 早停")
            break

    模型.load_state_dict(最优权重)
    return 训史, 验史, 最优轮, 最优


def 块补全(模型, 潮汐, 标通道, 原始通道, 起始, 长度, mu, sd, 设备):
    """
    一次前向，吐整段。注意：循环里【没有任何模型调用】——
    这就是和 Step 6 的本质区别。
    """
    窗 = np.stack([np.stack([c[s - L:s] for c in 标通道], axis=-1) for s in 起始])
    with torch.no_grad():
        预测 = 模型(torch.from_numpy(窗.astype(np.float32)).to(设备)).cpu().numpy()

    残差 = 预测 * sd + mu           # 标准化空间 → 真实残差（米）

    结果 = np.full((len(起始), H_MAX), np.nan)
    for k, l in enumerate(长度):
        结果[k, :l] = 潮汐[起始[k]:起始[k] + l] + 残差[k, :l]
    return 结果, 残差


def 展开(起始, 长度, 结果, 总长):
    全 = np.full(总长, np.nan)
    for k, (s, l) in enumerate(zip(起始, 长度)):
        全[s:s + l] = 结果[k, :l]
    return 全


def main():
    print("=" * 78)
    print("Step 9  整块输出：一次吐出 91 天，不再一步一步滚")
    print("=" * 78)

    设备 = 选择设备()
    torch.manual_seed(随机种子)

    zt = np.load(OUTDIR / "水位_主表.npz")
    t_arr = zt["time"]
    x_full = zt["Lview"]

    dz = np.load(OUTDIR / "缺损_长缺口.npz")
    x_true, x_obs, mask = dz["x_true"], dz["x_obs"], dz["mask"]
    N = len(mask)

    # ---- 1. 潮汐分解（与 Step 7 同口径，保证可比）------------------
    print("\n[1] 6 分潮分解（与 Step 7 同口径）")
    潮汐 = 基线_调和分析(t_arr, x_obs, verbose=False)
    r本 = x_obs - 潮汐

    邻原 = {}
    for 站 in ["van1", "Astoria"]:
        邻原[站] = zt[站] - 基线_调和分析(t_arr, zt[站], verbose=False)
        可s = ~np.isnan(邻原[站])
        print(f"    {站}: 残差 std = {np.std(邻原[站][可s]):.4f} m")

    可 = ~np.isnan(r本)
    print(f"    Lview: 残差 std = {np.std(r本[可]):.4f} m"
          f"（原水位 std = {np.std(x_obs[可]):.4f} m）")

    # ---- 2. 时间切分（沿用 Step 4 的纪律）-----------------------------
    b1 = int(np.searchsorted(t_arr, np.datetime64("2007-01-01")))
    b2 = int(np.searchsorted(t_arr, np.datetime64("2008-01-01")))
    print("\n[2] 按时间切分：训练 2003–2006 / 验证 2007 / 测试 2008–2009")

    # ---- 3. 短缺口数据（用它自己的残差，别混用长缺口那份）------------
    dzs = np.load(OUTDIR / "缺损_短缺口.npz")
    短真, 短obs, 短mask = dzs["x_true"], dzs["x_obs"], dzs["mask"]
    短潮 = 基线_调和分析(dzs["time"], 短obs, verbose=False)
    r短 = 短obs - 短潮

    短段 = 找缺口段(短mask)
    短起 = np.array([s for s, _ in 短段])
    短长 = np.array([l for _, l in 短段])
    有效 = 短起 >= L                       # 历史窗口不够的段跳过
    短起, 短长 = 短起[有效], 短长[有效]
    print(f"\n    短缺口有效样本 {len(短起)} / {len(短段)} 段")

    长段 = 找缺口段(mask)
    长起 = np.array([s for s, _ in 长段])
    长长 = np.array([l for _, l in 长段])

    旧 = np.load(OUTDIR / "分解结果.npz")
    分解AR长 = 旧["分解长"]
    纯AR长 = 旧["纯LSTM长"]
    分解AR短 = 旧["分解短"]
    # ★ 注意：LSTM短 存在 "训练结果.npz" 里，不在 "分解结果.npz"
    短LSTM = np.load(OUTDIR / "训练结果.npz")["LSTM短"]

    组 = [("①单通道", [("Lview", r本)]),
          ("②三通道", [("Lview", r本), ("van1", 邻原["van1"]),
                       ("Astoria", 邻原["Astoria"])])]

    结果表, 残差诊断 = {}, {}

    for 名, 通道定义 in 组:
        print("\n" + "=" * 78)
        print(f"[3] 训练整块模型 {名}（输入特征 = {len(通道定义)}）")
        print("=" * 78)

        # 每个通道用自己的统计量标准化：只用训练段
        原始 = [c for _, c in 通道定义]
        mu = np.nanmean(原始[0][:b1])
        sd = np.nanstd(原始[0][:b1])
        print(f"    本站残差标准化: mu={mu:.4f}, sd={sd:.4f}")

        mus = [np.nanmean(c[:b1]) for c in 原始]
        sds = [np.nanstd(c[:b1]) for c in 原始]
        标 = [(c - m) / s for c, m, s in zip(原始, mus, sds)]

        print(f"    造样本（H_MAX={H_MAX}，要求「历史 L + 未来 H」全部无缺测）")
        训X, 训Y = 造块样本(标, 0, b1, 采样步长)
        验X, 验Y = 造块样本(标, b1, b2, 采样步长)
        print(f"    训练 {len(训X):,} / 验证 {len(验X):,}")

        训载 = DataLoader(TensorDataset(torch.from_numpy(训X), torch.from_numpy(训Y)),
                         批量, shuffle=True)
        验载 = DataLoader(TensorDataset(torch.from_numpy(验X), torch.from_numpy(验Y)),
                         批量, shuffle=False)

        配置 = 模型配置(输入特征=len(原始), 隐藏维度=64, 层数=2,
                        dropout=0.1, 输出维度=H_MAX)
        模型 = 潮位LSTM(配置).to(设备)
        print(f"    参数量 {统计参数量(模型):,}（其中输出头 64×{H_MAX} 占大头）")

        训史, 验史, 最优轮, 最优 = 训练(模型, 训载, 验载, 设备)
        print(f"    最佳第 {最优轮} 轮，验证 MSE {最优:.5f}")
        torch.save({"state_dict": 模型.state_dict(),
                    "配置": dataclasses.asdict(配置),
                    "mu": mu, "sd": sd, "L": L, "H": H_MAX},
                   OUTDIR / f"整块权重_{名}.pt")

        # 长缺口：一次前向吐 2184 步
        t0 = time.time()
        补长, 残长 = 块补全(模型, 潮汐, 标, 原始, 长起, 长长, mu, sd, 设备)
        长整 = 展开(长起, 长长, 补长, N)
        print(f"    长缺口补全（8 段 × 2184 步，一次前向）：{time.time() - t0:.2f}s")

        # 短缺口：用短缺口自己的残差序列做输入窗口
        标短 = [(r短 - mus[0]) / sds[0]]
        if len(原始) > 1:
            标短 += [(c - m) / s for c, m, s in zip(原始[1:], mus[1:], sds[1:])]
        补短, 残短 = 块补全(模型, 短潮, 标短, [r短] + 原始[1:],
                            短起, 短长, mu, sd, 设备)
        短整 = 展开(短起, 短长, 补短, N)

        m长 = 评估(x_true, 长整, mask)
        m短 = 评估(短真, 短整, 短mask)
        结果表[名] = (长整, 短整)
        残差诊断[名] = 残长

        print(f"    → 长缺口 RMSE {m长.rmse:.3f} | MAE {m长.mae:.3f} | "
              f"MAPE {m长.mape:.1f} | R² {m长.r2:.3f}")
        print(f"    → 短缺口 RMSE {m短.rmse:.3f} | MAE {m短.mae:.3f} | "
              f"MAPE {m短.mape:.1f} | R² {m短.r2:.3f}")
        print(f"    → 诊断：缺口内预测残差 均值 {np.mean(残长[:, :720]):+.4f} m、"
              f"std {np.std(残长[:, :720]):.4f} m（残差本身 std ≈ 0.44 m）")

    # ---- 4. 总表 -----------------------------------------------------
    print("\n" + "=" * 78)
    print("[4] 长缺口（8 段，30–91 天）")
    print("=" * 78)
    print(f"{'方法':<30}{'RMSE(m)':>10}{'MAE(m)':>10}{'MAPE(%)':>10}{'R²':>9}")
    print("-" * 78)
    表长 = [("调和分析（只外推潮汐）", 潮汐),
            ("纯 LSTM 递归（Step 6）", 纯AR长),
            ("分解 + 递归（Step 7）", 分解AR长)]
    表长 += [(f"分解 + 整块 {k}", v[0]) for k, v in 结果表.items()]
    for 名, 预 in 表长:
        m = 评估(x_true, 预, mask)
        print(f"{名:<30}{m.rmse:>10.3f}{m.mae:>10.3f}{m.mape:>10.1f}{m.r2:>9.3f}")
    print("-" * 78)

    print("\n" + "=" * 78)
    print("[5] 短缺口（39 段，6–144 h）")
    print("=" * 78)
    print(f"{'方法':<30}{'RMSE(m)':>10}{'MAE(m)':>10}{'MAPE(%)':>10}{'R²':>9}")
    print("-" * 78)
    表短 = [("调和分析", 短潮),
            ("纯 LSTM 递归（Step 6）", 短LSTM),
            ("分解 + 递归（Step 7）", 分解AR短)]
    表短 += [(f"分解 + 整块 {k}", v[1]) for k, v in 结果表.items()]
    for 名, 预 in 表短:
        m = 评估(短真, 预, 短mask)
        print(f"{名:<30}{m.rmse:>10.3f}{m.mae:>10.3f}{m.mape:>10.1f}{m.r2:>9.3f}")
    print("-" * 78)

    # ---- 5. 滞后分桶：整块输出到底有没有治住漂移 ---------------------
    最好 = min(结果表, key=lambda k: 评估(x_true, 结果表[k][0], mask).rmse)
    print(f"\n[6] 误差随滞后变化（「整块」一列取 {最好}）")
    滞后, 真, 谐, 递, 整 = [], [], [], [], []
    for s, l in 长段:
        滞后.append(np.arange(1, l + 1))
        真.append(x_true[s:s + l])
        谐.append(潮汐[s:s + l])
        递.append(分解AR长[s:s + l])
        整.append(结果表[最好][0][s:s + l])
    滞后, 真, 谐, 递, 整 = map(np.concatenate, (滞后, 真, 谐, 递, 整))

    print(f"{'滞后范围':<16}{'点数':>7}{'调和':>9}{'递归':>10}{'整块':>10}"
          f"{'整块/递归':>11}")
    print("-" * 78)
    for a, b in [(1, 6), (7, 24), (25, 72), (73, 168), (169, 720), (721, 10 ** 9)]:
        选 = (滞后 >= a) & (滞后 <= b)
        if not 选.any():
            continue
        名 = f"{a}–{b} h" if b < 10 ** 9 else f"> {a} h"
        r谐 = np.sqrt(np.mean((谐[选] - 真[选]) ** 2))
        r递 = np.sqrt(np.mean((递[选] - 真[选]) ** 2))
        r整 = np.sqrt(np.mean((整[选] - 真[选]) ** 2))
        print(f"{名:<16}{选.sum():>7}{r谐:>9.3f}{r递:>10.3f}{r整:>10.3f}"
              f"{r整 / r递:>10.2f}×")
    print("-" * 78)

    # ---- 6. 存结果 + 画图 -------------------------------------------
    存 = {"t": t_arr, "x_true": x_true, "mask": mask, "潮汐": 潮汐,
          "长起": 长起, "长长": 长长, "递归长": 分解AR长}
    for i, (k, v) in enumerate(结果表.items()):
        存[f"长_{i}"] = v[0]
        存[f"短_{i}"] = v[1]
    np.savez_compressed(OUTDIR / "整块结果.npz", **存)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Arial Unicode MS"]
    plt.rcParams["axes.unicode_minus"] = False

    tt = pd.to_datetime(pd.Series(t_arr))
    最长 = int(np.argmax(长长))
    s, l = 长段[最长]
    图, (上, 下) = plt.subplots(2, 1, figsize=(14, 9.5), layout="constrained")
    界 = (max(0, s - 72), min(N, s + l + 120))

    上.plot(tt[界[0]:界[1]], x_true[界[0]:界[1]], "k-", lw=0.8, label="真实观测")
    上.plot(tt[界[0]:界[1]], 潮汐[界[0]:界[1]], "#ff7f0e", lw=0.9,
            label=f"调和 {评估(x_true, 潮汐, mask).rmse:.3f}")
    上.plot(tt[界[0]:界[1]], 分解AR长[界[0]:界[1]], "#7f7f7f", lw=0.9,
            label=f"分解+递归 {评估(x_true, 分解AR长, mask).rmse:.3f}")
    for k, (名, (长, _)) in enumerate(结果表.items()):
        上.plot(tt[界[0]:界[1]], 长[界[0]:界[1]], lw=1.1,
                label=f"整块{名[1]} {评估(x_true, 长, mask).rmse:.3f}")
    上.axvspan(tt[s], tt[s + l], color="orange", alpha=0.12)
    上.set_title(f"A  {l // 24} 天缺口：递归式漂移，整块式守住潮汐形状")
    上.set_ylabel("水位 (m)")
    上.legend(ncol=3, fontsize=8)

    下.plot(tt[s:s + 720], x_true[s:s + 720], "k-", lw=1.4, label="真实观测")
    下.plot(tt[s:s + 720], 潮汐[s:s + 720], "#ff7f0e", lw=1.0, label="调和")
    下.plot(tt[s:s + 720], 分解AR长[s:s + 720], "#7f7f7f", lw=1.0, label="分解+递归")
    for 名, (长, _) in 结果表.items():
        下.plot(tt[s:s + 720], 长[s:s + 720], lw=1.2, label=f"整块{名[1]}")
    下.set_title("B  前 30 天放大：递归式约第 5 天开始偏，整块式守住相位")
    下.set_ylabel("水位 (m)")
    下.set_xlabel("时间")
    下.legend(ncol=3, fontsize=8)

    图.savefig(BASE / "整块补全对比.png", dpi=140)
    print("\n已保存: 数据/整块结果.npz 与 整块补全对比.png")

    print("\n" + "=" * 78)
    print("Step 9 完成。")
    print("=" * 78)


if __name__ == "__main__":
    main()
