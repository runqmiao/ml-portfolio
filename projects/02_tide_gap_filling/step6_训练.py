# -*- coding: utf-8 -*-
"""
============================================================
Step 6：正式训练 —— 早停、滚动补全、第一次真实对比
============================================================

【这一步在整条流水线里的位置】
  数据 → 考卷 → 基线 → 数据集 → 模型(体检) → 【正式训练 + 补全】 → 结论

  这是第一次能回答那个问题：**LSTM 到底打败调和分析了没有？**

【本步要掌握的知识点】

  ★ 知识点 1：model.train() 和 model.eval() 不是可有可无的
      这两个方法切换的是【行为模式】，不是"训练/不训练"的开关：
        model.train() : 打开 dropout、BatchNorm 用当前 batch 的统计量
        model.eval()  : 关掉 dropout、BatchNorm 用训练期累计的统计量
      如果在验证时忘了 eval()，dropout 还在随机丢神经元 →
      同一个验证集每次算出来的 loss 都不一样 → 早停判据会乱跳 →
      你可能在"运气好"的那一轮停下来。这类错误不报错，只会让你
      偷偷地多跑几十轮、并且挑到一个不靠谱的模型。

      配套：验证/推理一定要包在 torch.no_grad() 里。
      否则 PyTorch 会为每一步都建计算图，显存涨得飞快、速度也慢一倍。

  ★ 知识点 2：早停（early stopping）到底在做什么
      训练集 loss 单调下降是必然的（模型在拟合它见到的数据）；
      验证集 loss 会先降后升，那个"谷底"才是泛化最好的点。
      早停 = 盯着验证 loss，连续 耐心 轮没改善就停，然后【恢复】到最佳那一轮的权重。

      ★ 两个细节，80% 的人会漏：
        (a) 必须恢复最佳权重，不能停在最后一轮 —— 因为最后一轮往往已经过拟合。
        (b) 早停看的是【验证集】，不是测试集。测试集只能用一次，
            用它来选模型 = 把测试集变成了验证集，那你报告的分数就不再有意义。
            这条是机器学习里最基本的纪律。

  ★ 知识点 3：为什么评估用的 loss 和训练用的 loss 不是一回事
      训练时的 loss 是【优化目标】，可以带正则项；
      评估时的 loss 是【测量】，不该带正则项，否则你测的是
      "正则化后的目标函数"，不是"这个模型预测得准不准"。
      这和你之前问过的 J_train / J_test 不带正则项是同一个道理。

  ★ 知识点 4：滚动补全（autoregressive imputation）与误差累积
      模型只会"看 L 步、预测 1 步"。那 2184 小时的缺口怎么补？
      答案：从缺口起点开始，预测第 1 步 → 把它当成真实值塞回输入窗口 →
            窗口右移一格 → 预测第 2 步 → …… 直到补满。

      这就是 2021 那篇论文自己承认的局限之一（Model2/3 用 Model1 填补的
      假数据当训练样本）。机制上，第一步的小误差会进入输入，
      第二步在"错的输入"上预测，误差再叠加 —— 缺口越长，漂移越明显。
      所以我们后面一定要按缺口长度分档看误差，而不是只报一个总平均。

      本步的实现顺手做了一个优化：**把 8 段缺口的"同一时刻"拼成一个 batch**，
      这样 2184 步循环里每次只做 1 次前向，而不是 8 × 2184 次。
      补全本身是串行的，但不同缺口之间可以并行 —— 这是很实用的加速思路。

  ★ 知识点 5：反标准化
      模型在标准化空间里工作（mean=0, std=1）。算 RMSE 之前必须换回米：
          真实值 = 标准化值 × sd + mu
      忘了换回来，你的 RMSE 就是"几个标准差"，没有物理意义，
      也没法和基线（单位是米）比较。这是很容易犯的低级错误。

【本步产出】
  1. 训练/验证 loss 曲线（含早停标记）
  2. test 上的单步预测精度
  3. 长缺口 / 短缺口两套滚动补全结果，与五个基线同表对比
  4. 一张「91 天缺口」的 LSTM vs 调和分析 vs 真值对照图
============================================================
"""

import copy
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
from src.baselines import 全部基线
from src.models import 模型配置, 潮位LSTM, 统计参数量, 选择设备

随机种子 = 2024
批量 = 256
学习率 = 1e-3
轮数上限 = 20
耐心 = 4          # 连续 4 轮验证 loss 无改善就停


# ============================================================
# 训练 + 早停
# ============================================================
def 训练(模型, 训练集, 验证集, 设备):
    """
    返回 (训练loss历史, 验证loss历史, 最佳轮次, 最佳验证loss)。
    结束时模型参数已被恢复成最佳那一轮。
    """
    损失函数 = nn.MSELoss()
    优化器 = torch.optim.Adam(模型.parameters(), lr=学习率)

    最优 = float("inf")
    最优轮 = 0
    最优权重 = None
    无改善 = 0
    训史, 验史 = [], []

    for 轮 in range(1, 轮数上限 + 1):
        t0 = time.time()

        # ---- 训练：train 模式，dropout 生效 ----
        模型.train()
        累计 = 0.0
        for xb, yb in 训练集:
            xb, yb = xb.to(设备), yb.to(设备)
            优化器.zero_grad()
            损失 = 损失函数(模型(xb), yb)
            损失.backward()
            优化器.step()
            累计 += 损失.item() * len(xb)
        训均 = 累计 / len(训练集.dataset)

        # ---- 验证：eval 模式，dropout 关闭，且不建计算图 ----
        模型.eval()
        累计 = 0.0
        with torch.no_grad():
            for xb, yb in 验证集:
                xb, yb = xb.to(设备), yb.to(设备)
                累计 += 损失函数(模型(xb), yb).item() * len(xb)
        验均 = 累计 / len(验证集.dataset)

        训史.append(训均)
        验史.append(验均)
        标记 = ""
        if 验均 < 最优:
            最优, 最优轮 = 验均, 轮
            # deepcopy 是必须的：state_dict() 返回的是"引用"，不拷贝的话
            # 后续训练会把这个字典里的张量一起改掉，你保存的"最佳权重"会变成最后一轮。
            最优权重 = copy.deepcopy(模型.state_dict())
            无改善 = 0
            标记 = "  ← 新的最佳，已保存"
        else:
            无改善 += 1

        print(f"  第 {轮:>2} 轮  train {训均:.5f}  val {验均:.5f}"
              f"  ({time.time() - t0:.0f}s){标记}")

        if 无改善 >= 耐心:
            print(f"  → 连续 {耐心} 轮验证 loss 没有改善，早停。")
            break

    模型.load_state_dict(最优权重)
    return 训史, 验史, 最优轮, 最优


# ============================================================
# 滚动补全
# ============================================================
def 滚动补全(模型, x_obs, 起始, 长度, L, mu, sd, 设备):
    """
    从每段缺口的起点开始，一步一预测、把预测塞回窗口，直到补满。

    参数
    起始 : (n,) 每段缺口在原始序列中的起始下标
    长度 : (n,) 每段缺口的真实长度
    L    : 模型的历史窗口长度（必须与训练时一致，否则形状对不上）

    返回 : (n, 最大长度) 的补全矩阵，单位已换回米
    """
    n = len(起始)
    最大长 = int(长度.max())
    结果 = np.full((n, 最大长), np.nan, dtype=np.float32)

    # 每个缺口取"洞前 L 步"当初始窗口。Step 2 的 margin 保证了这里全是观测值。
    窗 = np.stack([x_obs[s - L:s] for s in 起始]).astype(np.float32)
    缓冲 = torch.from_numpy((窗 - mu) / sd)          # 标准化，和训练时一致

    for t in range(最大长):
        活跃 = np.nonzero(长度 > t)[0]               # 还没补完的缺口
        if 活跃.size == 0:
            break
        xb = 缓冲[活跃].unsqueeze(-1).to(设备)        # (活跃数, L, 1)
        with torch.no_grad():
            预测 = 模型(xb).cpu().squeeze(-1)          # (活跃数,)
        结果[活跃, t] = 预测.numpy()
        # 窗口右移一格，把刚预测出来的值接到末尾 —— 这就是"自回归"
        缓冲[活跃] = torch.cat([缓冲[活跃][:, 1:], 预测.unsqueeze(1)], dim=1)

    return 结果 * sd + mu      # ★ 反标准化，换回米


def 展开成长序列(起始, 长度, 结果, 总长):
    """把 (n, 最大长) 的补全矩阵铺回整条 61368 点的序列上。"""
    全 = np.full(总长, np.nan)
    for k, (s, Lk) in enumerate(zip(起始, 长度)):
        全[s:s + Lk] = 结果[k, :Lk]
    return 全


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


# ============================================================
# 主流程
# ============================================================
def main():
    print("=" * 78)
    print("Step 6  正式训练 + 滚动补全")
    print("=" * 78)

    设备 = 选择设备()
    torch.manual_seed(随机种子)

    # ---- 1. 数据 -----------------------------------------------------
    z = np.load(OUTDIR / "滑窗_监督单步.npz")
    mu, sd, L = float(z["mu"]), float(z["sd"]), int(z["L"])

    def 组加载器(名, 打乱):
        X = z[f"X_{名}"][:, :, None].astype(np.float32)   # 补上 features 那一维
        y = z[f"y_{名}"].astype(np.float32)
        return DataLoader(TensorDataset(torch.from_numpy(X), torch.from_numpy(y)),
                          批量, shuffle=打乱, num_workers=0)

    训载 = 组加载器("训练", True)     # 段内打乱 batch：允许，且有益
    验载 = 组加载器("验证", False)    # 验证不打乱，保证每轮评估的是同一批数据
    测载 = 组加载器("测试", False)
    测X = z["X_测试"][:, :, None].astype(np.float32)
    测y = z["y_测试"].astype(np.float32)

    print(f"\n训练 {len(训载.dataset):,} 样本 / 验证 {len(验载.dataset):,} / "
          f"测试 {len(测载.dataset):,}   (L={L}, mu={mu:.3f}, sd={sd:.3f})")

    # ---- 2. 模型 -----------------------------------------------------
    配置 = 模型配置(输入特征=1, 隐藏维度=64, 层数=2, dropout=0.1, 输出维度=1)
    模型 = 潮位LSTM(配置).to(设备)
    print(f"模型: 2×LSTM(64) + Linear(1)，参数量 {统计参数量(模型):,}")

    # ---- 3. 训练（支持从 checkpoint 恢复）-----------------------------
    # ★ 工程习惯：训练脚本要能"接着跑"，而不是每次都从零重来。
    #   模型调试阶段你会反复改动"训练后的评估与画图"部分，
    #   每次都重训 2 分钟纯属浪费。有了 checkpoint，加 --重训 才真正重新训练。
    权重路径 = OUTDIR / "正式训练权重.pt"
    if 权重路径.exists() and "--重训" not in sys.argv:
        ckpt = torch.load(权重路径, map_location="cpu", weights_only=False)
        模型.load_state_dict(ckpt["state_dict"])
        训史 = list(ckpt["训史"])
        验史 = list(ckpt["验史"])
        最优轮, 最优 = ckpt["最优轮"], ckpt["最优"]
        print(f"\n从 checkpoint 恢复模型（最佳第 {最优轮} 轮，验证 MSE {最优:.5f}）")
        print("  想重新训练请加 --重训")
    else:
        print("\n" + "-" * 78)
        print(f"训练：Adam lr={学习率}，最多 {轮数上限} 轮，早停耐心 {耐心}")
        print("-" * 78)
        训史, 验史, 最优轮, 最优 = 训练(模型, 训载, 验载, 设备)
        print(f"\n最佳轮次 {最优轮}，验证 MSE {最优:.5f}"
              f"（≈ RMSE {np.sqrt(最优) * sd:.4f} m），已恢复到该轮权重。")

    # ★ checkpoint 里【只放】张量、数字、字符串、dict、list —— 不要放自定义类实例。
    #   我一开始写的是 "配置": 配置（一个 dataclass 实例），结果 torch.save 直接报：
    #       PicklingError: can't pickle global identifier '模型配置'
    #   原因是 pickle 要把"这个类"也序列化进去，于是 checkpoint 就和你当前的
    #   代码结构绑死了：哪天你把 模型配置 改名或挪到别的文件，老权重就加载不了。
    #   正确做法是转成普通 dict（asdict），加载时再重建。
    import dataclasses
    torch.save({"state_dict": 模型.state_dict(),
                "配置": dataclasses.asdict(配置),
                "mu": mu, "sd": sd, "L": L,
                "训史": list(训史), "验史": list(验史),
                "最优轮": 最优轮, "最优": 最优},
               OUTDIR / "正式训练权重.pt")

    # ---- 4. 测试集单步精度 -------------------------------------------
    print("\n" + "-" * 78)
    print("测试集单步预测（2008–2009，模型从未见过这两年）")
    print("-" * 78)
    模型.eval()
    预测 = []
    with torch.no_grad():
        for i in range(0, len(测X), 1024):
            xb = torch.from_numpy(测X[i:i + 1024]).to(设备)
            预测.append(模型(xb).cpu().numpy().ravel())
    预测 = np.concatenate(预测)
    单步 = 评估((测y.ravel() * sd + mu), (预测 * sd + mu))
    print(f"  单步 RMSE = {单步.rmse:.3f} m   MAE = {单步.mae:.3f} m   "
          f"R² = {单步.r2:.3f}")

    # ---- 5. 滚动补全：长缺口 -----------------------------------------
    print("\n" + "-" * 78)
    print("滚动补全：长缺口场景（8 段，30–91 天）")
    print("-" * 78)
    dz = np.load(OUTDIR / "缺损_长缺口.npz")
    t_arr, x_true, x_obs, mask = dz["time"], dz["x_true"], dz["x_obs"], dz["mask"]
    段长 = 找缺口段(mask)
    起始 = np.array([s for s, _ in 段长])
    长度 = np.array([l for _, l in 段长])
    print(f"  {len(段长)} 段，共 {长度.sum():,} 个待补点，最长 {长度.max()} 步")

    t0 = time.time()
    补长 = 滚动补全(模型, x_obs, 起始, 长度, L, mu, sd, 设备)
    print(f"  补完，用时 {time.time() - t0:.1f}s")
    LSTM长 = 展开成长序列(起始, 长度, 补长, len(mask))

    # 基线（同一套 src/baselines，实现只有一份）
    基线长 = 全部基线(t_arr, x_obs)

    print(f"\n{'方法':<22}{'RMSE(m)':>10}{'MAE(m)':>10}{'MAPE(%)':>10}{'R²':>9}")
    print("-" * 78)
    成绩 = {}
    for 名, 预 in list(基线长.items()) + [("LSTM 滚动补全", LSTM长)]:
        m = 评估(x_true, 预, mask)
        成绩[名] = m
        print(f"{名:<22}{m.rmse:>10.3f}{m.mae:>10.3f}{m.mape:>10.1f}{m.r2:>9.3f}")

    # ---- 6. 分缺口对比 -----------------------------------------------
    print("\n" + "-" * 78)
    print("按缺口拆分（看误差随长度怎么涨）")
    print("-" * 78)
    print(f"{'序号':<5}{'长度(天)':>10}{'调和分析':>11}{'LOCF':>10}{'LSTM':>10}{'差值':>10}")
    print("-" * 78)
    for k, (s, Lk) in enumerate(段长, 1):
        片 = np.zeros(len(mask), dtype=bool)
        片[s:s + Lk] = True
        片 &= ~mask
        谐 = np.sqrt(np.mean((基线长["调和分析(6分潮)"][片] - x_true[片]) ** 2))
        locf = np.sqrt(np.mean((基线长["LOCF 前向填充"][片] - x_true[片]) ** 2))
        lstm = np.sqrt(np.mean((LSTM长[片] - x_true[片]) ** 2))
        差 = (lstm - 谐) / 谐 * 100
        print(f"{k:<5}{Lk / 24:>10.1f}{谐:>11.3f}{locf:>10.3f}{lstm:>10.3f}"
              f"{差:>9.1f}%")
    print("-" * 78)
    print("差值 = (LSTM − 调和分析) / 调和分析。负数表示 LSTM 更好。")

    # ---- 6b. 误差随"滞后"增长：这才是 LSTM 输掉的真正原因 --------------
    # 把所有缺口内的点按"距洞起点多少小时"分桶。如果误差随滞后明显升高，
    # 就证明了这是【自回归误差累积】，而不是"模型本身不会预测"。
    # 注意：模型单步测试 R²=0.998，说明它"预测下一步"非常准 ——
    # 失败发生在"用自己的预测当输入、连续滚 2000 步"这个环节。
    print("\n" + "-" * 78)
    print("误差随「距洞起点的小时数」变化（自回归误差累积的直接证据）")
    print("-" * 78)

    滞后, 真, 谐, 网 = [], [], [], []
    for s, Lk in 段长:
        滞后.append(np.arange(1, Lk + 1))
        真.append(x_true[s:s + Lk])
        谐.append(基线长["调和分析(6分潮)"][s:s + Lk])
        网.append(LSTM长[s:s + Lk])
    滞后 = np.concatenate(滞后)
    真 = np.concatenate(真)
    谐 = np.concatenate(谐)
    网 = np.concatenate(网)

    桶 = [(1, 6), (7, 24), (25, 72), (73, 168), (169, 720), (721, 10 ** 9)]
    print(f"{'滞后范围':<18}{'点数':>8}{'调和分析':>11}{'LSTM':>10}{'倍数':>9}")
    print("-" * 78)
    for a, b in 桶:
        选 = (滞后 >= a) & (滞后 <= b)
        if not 选.any():
            continue
        名 = f"{a}–{b} h" if b < 10 ** 9 else f"> {a} h"
        r谐 = np.sqrt(np.mean((谐[选] - 真[选]) ** 2))
        r网 = np.sqrt(np.mean((网[选] - 真[选]) ** 2))
        print(f"{名:<18}{选.sum():>8}{r谐:>11.3f}{r网:>10.3f}"
              f"{r网 / r谐:>8.1f}×")
    print("-" * 78)
    print("读法：lag 1–6 h 时 LSTM 也许还很准；到了几百小时后误差单调升高，")
    print("      这说明模型每一步都在自己的误差上继续预测，漂移被不断放大。")
    print("      这也是 2021 那篇论文 Model2/3 用 Model1 的填补结果当训练样本，")
    print("      自己承认的局限 —— 我们现在用数据把它量化出来了。")

    # ---- 7. 滚动补全：短缺口 -----------------------------------------
    print("\n" + "-" * 78)
    print("滚动补全：短缺口场景（40 段，6–144 小时）")
    print("-" * 78)
    dz2 = np.load(OUTDIR / "缺损_短缺口.npz")
    t2, xt2, xo2, mk2 = dz2["time"], dz2["x_true"], dz2["x_obs"], dz2["mask"]
    段2 = 找缺口段(mk2)
    起2 = np.array([s for s, _ in 段2])
    长2 = np.array([l for _, l in 段2])
    # 前面凑不齐 L 步历史的缺口无法补全（Step 4 造样本时也是这么过滤的）
    有效2 = 起2 >= L
    print(f"  {len(段2)} 段中 {int(有效2.sum())} 段有效"
          f"（{int((~有效2).sum())} 段因历史不足 L={L} 被跳过）")
    起2, 长2 = 起2[有效2], 长2[有效2]
    补短 = 滚动补全(模型, xo2, 起2, 长2, L, mu, sd, 设备)
    LSTM短 = 展开成长序列(起2, 长2, 补短, len(mk2))
    基线短 = 全部基线(t2, xo2)
    print(f"\n{'方法':<22}{'RMSE(m)':>10}{'MAE(m)':>10}{'MAPE(%)':>10}{'R²':>9}")
    print("-" * 78)
    for 名, 预 in list(基线短.items()) + [("LSTM 滚动补全", LSTM短)]:
        m = 评估(xt2, 预, mk2)
        print(f"{名:<22}{m.rmse:>10.3f}{m.mae:>10.3f}{m.mape:>10.1f}{m.r2:>9.3f}")

    # ---- 8. 存结果 ---------------------------------------------------
    np.savez_compressed(OUTDIR / "训练结果.npz",
                        t=t_arr, x_true=x_true, mask=mask,
                        训史=np.array(训史), 验史=np.array(验史),
                        最优轮=最优轮,
                        LSTM长=LSTM长, LSTM短=LSTM短,
                        短t=t2, 短真=xt2, 短mask=mk2)
    print(f"\n已保存: {(OUTDIR / '训练结果.npz').relative_to(BASE.parent)}")

    # ---- 9. 两张图 ---------------------------------------------------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Arial Unicode MS"]
    plt.rcParams["axes.unicode_minus"] = False

    # 9a 训练曲线
    图, 轴 = plt.subplots(figsize=(9, 4.6), layout="constrained")
    轴.plot(range(1, len(训史) + 1), 训史, "o-", lw=1.6, ms=4, label="训练 loss")
    轴.plot(range(1, len(验史) + 1), 验史, "s-", lw=1.6, ms=4, label="验证 loss")
    轴.axvline(最优轮, color="green", ls="--", lw=1.2,
               label=f"最佳轮次 {最优轮}")
    轴.set_yscale("log")
    轴.set_xlabel("轮次 (epoch)")
    轴.set_ylabel("MSE（标准化空间，对数刻度）")
    轴.set_title("训练/验证 loss：验证曲线的最小点才是泛化最好的点")
    轴.legend()
    图.savefig(BASE / "训练曲线.png", dpi=140)

    # 9b 最长那一段缺口的对照
    最长序 = int(np.argmax(长度))
    s, Lk = 段长[最长序]
    tt = pd.to_datetime(pd.Series(t_arr))
    窗0 = max(0, s - 72)
    窗1 = min(len(mask), s + Lk + 72)

    图, (上, 下) = plt.subplots(2, 1, figsize=(14, 9), layout="constrained")
    上.plot(tt[窗0:窗1], x_true[窗0:窗1], color="k", lw=0.8, label="真实值")
    上.plot(tt[窗0:窗1], 基线长["调和分析(6分潮)"][窗0:窗1],
            color="#d62728", lw=1.1, label="调和分析（只看潮汐）")
    上.plot(tt[窗0:窗1], LSTM长[窗0:窗1], color="#1f77b4", lw=1.1, label="LSTM 滚动补全")
    上.axvspan(tt[s], tt[s + Lk], color="orange", alpha=0.12)
    上.set_title(f"A  {Lk // 24} 天缺口全景（{str(tt[s])[:10]} 开始）")
    上.set_ylabel("水位 (m)")
    上.legend(ncol=3, fontsize=9)

    下.plot(tt[s:s + 120], x_true[s:s + 120], color="k", lw=1.6, marker="o", ms=3,
            label="真实值")
    下.plot(tt[s:s + 120], 基线长["调和分析(6分潮)"][s:s + 120],
            color="#d62728", lw=1.3, label="调和分析")
    下.plot(tt[s:s + 120], LSTM长[s:s + 120], color="#1f77b4", lw=1.3, label="LSTM")
    下.set_title("B  缺口前 5 天放大：看谁真正跟上了潮汐形状")
    下.set_ylabel("水位 (m)")
    下.set_xlabel("时间")
    下.legend(ncol=3, fontsize=9)
    图.savefig(BASE / "补全对比_长缺口.png", dpi=140)

    print(f"已保存图: 训练曲线.png / 补全对比_长缺口.png")

    print("\n" + "=" * 78)
    print("Step 6 完成。下一步: step7_分解.py —— 潮汐交给物理，残差交给网络")
    print("=" * 78)


if __name__ == "__main__":
    main()
