# -*- coding: utf-8 -*-
"""
============================================================
Step 5：模型 —— 先证明"它有能力背下来"，再谈泛化
============================================================

【这一步在整条流水线里的位置】
  数据 → 考卷 → 基线 → 数据集 → 【模型 + sanity check】 → 正式训练
  注意：这一步【不是】正式训练。它是"体检"。

【本步要掌握的知识点】

  ★ 知识点 1：先过拟合一个小样本，是最省时间的调试顺序
      拿到新模型，绝大多数人的第一反应是"拿全量数据跑，看 val loss"。
      这是效率最低的做法，因为 val loss 高有三种完全不同的原因：
        (a) 模型容量不够（该调大）
        (b) 正则/数据太少导致过拟合（该调小或加数据）
        (c) 根本是管道坏了（dtype 错、形状错、设备不一致、学习率错）
      你从 val loss 根本分不清是哪一种，只能瞎试。

      正确做法：先拿 600 个样本，关掉正则、开大学习率，硬训练到 loss≈0。
        - 能降到 ≈0  → 说明模型容量够、管道通，问题只可能是泛化 → 再回去调
        - 降不下去   → 说明是 (c)，去查代码，别动超参

      一句话记住：**过拟合不是 bug，它证明你的机器是好的。**

  ★ 知识点 2：为什么过拟合检查要"关掉一切防过拟合的东西"
      dropout = 0，weight decay = 0，early stopping 不要。
      因为这些东西的存在就是为了阻止 loss 到 0。你一边想验证"能不能降到底"，
      一边又开着阻力，那是自相矛盾。

  ★ 知识点 3：dtype —— 又一个静默杀手
      numpy 默认 float64，PyTorch 默认 float32。
      直接把 numpy 数组塞进模型会报：
          RuntimeError: mat1 and mat2 must have the same dtype, but got Double and Float
      所以必须 .astype(np.float32)。这类错误至少会报错，比形状错好一点；
      但如果两边都是 float32 而你忘了除标准差，那才是真的无声出错。

  ★ 知识点 4：DataLoader 的 shuffle
      这里 shuffle=True 是【正确】的，理由见 Step 4：
      我们已经在训练集内部了，打乱 batch 能让梯度更新更稳。
      禁止的是"把 val/test 混进 train 再打乱"，不是禁止 batch 打乱。

  ★ 知识点 5：loss 的数值读法
      我们的数据已经标准化（mean=0, std=1），所以 MSE=1 相当于"跟猜均值一样差"。
      MSE < 0.01 相当于 RMSE < 0.1 个标准差（≈0.058 m），肉眼几乎看不出偏差。
      判断"背下来了没有"，就看它能不能压到 0.005 以下。

【本步产出】
  1. 一张 loss 曲线图，肉眼验证收敛
  2. 一个过拟合小样本的权重文件（证明管道通，也给后面演示用）
============================================================
"""

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

BASE = Path(__file__).resolve().parent
OUTDIR = BASE / "数据"
sys.path.insert(0, str(BASE))          # 让 "from src.models import ..." 一定能找到

from src.models import 模型配置, 潮位LSTM, 统计参数量, 选择设备

随机种子 = 42
小样本数 = 600        # 只用 600 个窗口，够不够证明"能背下来"？够了
轮数 = 300


def main():
    print("=" * 78)
    print("Step 5  模型 sanity check（过拟合小样本）")
    print("=" * 78)

    # ---- 1. 设备 ------------------------------------------------------
    设备 = 选择设备()

    # 设备只是个"标签"，不代表任何东西都在上面。真正的迁移有两处：
    #   model.to(设备)        模型参数搬过去
    #   x.to(设备), y.to(设备) 每个 batch 的数据搬过去
    # 漏掉任何一处都会报 "Expected all tensors to be on the same device"。
    torch.manual_seed(随机种子)

    # ---- 2. 取数据 ----------------------------------------------------
    z = np.load(OUTDIR / "滑窗_监督单步.npz")
    X二维 = z["X_训练"][:小样本数]
    y = z["y_训练"][:小样本数].astype(np.float32)
    sd = float(z["sd"])

    # ★ 关键一步：把 (n, 336) 补成 (n, 336, 1)
    #   Step 4 造出来的是【二维】(样本, 时间)，因为当时只有一个变量，没必要多一维。
    #   但 LSTM 要的是【三维】(样本, 时间, 变量数)。
    #   用 [:, :, None]（等价于 np.expand_dims(..., axis=-1)）在最后加一个长度为 1 的轴。
    #   如果你忘了这一步，报错是：
    #       RuntimeError: input.size(-1) must be equal to input_size.
    #       Expected 1, got 336
    #   因为它把"时间长度 336"当成了"变量数"。读这个报错就能立刻定位问题。
    X = X二维[:, :, None].astype(np.float32)

    print(f"\n小样本: X 二维 {X二维.shape} → 三维 {X.shape}  y {y.shape}"
          f"   (从训练段前 {小样本数} 个窗口取)")
    print(f"数据范围: X [{X.min():.2f}, {X.max():.2f}]  y [{y.min():.2f}, {y.max():.2f}]"
          f"   （已标准化，单位是「标准差」）")

    # ---- 3. 建模型 ----------------------------------------------------
    配置 = 模型配置(
        输入特征=1,
        隐藏维度=64,
        层数=2,
        dropout=0.0,      # ★ 体检时关掉 dropout
        输出维度=1,
    )
    模型 = 潮位LSTM(配置).to(设备)

    总数 = 统计参数量(模型)
    print(f"\n模型结构:\n{模型}")
    print(f"\n参数量明细:")
    for 名, p in 模型.named_parameters():
        print(f"  {名:<28}{str(tuple(p.shape)):>18}{p.numel():>8} 个")
    print(f"  {'合计':<28}{'':>18}{总数:>8} 个")

    # 手算核对：加深对结构的理解
    # ★ 这里踩了一个真实的坑，值得记住：
    #   教材上的 LSTM 每层只有一个偏置 b（长度 4×hidden），
    #   但 PyTorch 实际存了【两个】：bias_ih 和 bias_hh，各长 4×hidden。
    #   数学上 b = b_ih + b_hh 完全等价于一个偏置，
    #   分成两个纯粹是为了和 cuDNN 的实现对齐（性能考虑）。
    #   所以每层参数 = 4×(input+hidden)×hidden + 2×4×hidden
    #   —— 第一次手算时我漏了第二份偏置，差出 512 个，就是靠这个 assert 抓出来的。
    #   这就是"自检断言"的价值：它把"我以为我懂"变成"我知道我懂"。
    L1 = 4 * ((1 + 64) * 64) + 2 * 4 * 64
    L2 = 4 * ((64 + 64) * 64) + 2 * 4 * 64
    手算 = L1 + L2 + (64 * 1 + 1)
    print(f"\n手算核对: 第1层 {L1} + 第2层 {L2} + 输出层 {64 * 1 + 1} = {手算}")
    assert 总数 == 手算, "参数量手算和实际不一致，说明结构理解有偏差"

    # ---- 4. 形状验证：先空跑一次前向 --------------------------------
    print("\n" + "-" * 78)
    print("形状验证（不训练，只走一遍 forward）")
    print("-" * 78)
    with torch.no_grad():
        假输入 = torch.zeros(8, 336, 1, device=设备)      # (batch=8, seq=336, feat=1)
        假输出, (h_n, c_n) = 模型.lstm(假输入)
        print(f"输入              : {tuple(假输入.shape)}   = (batch, seq_len, features)")
        print(f"LSTM output       : {tuple(假输出.shape)}   = (batch, seq_len, hidden)")
        print(f"LSTM h_n          : {tuple(h_n.shape)}   = (层数, batch, hidden)")
        print(f"LSTM c_n          : {tuple(c_n.shape)}   = (层数, batch, hidden)")
        最终 = 模型(假输入)
        print(f"模型最终输出      : {tuple(最终.shape)}   = (batch, 输出维度)")
    print("  → 输出的 1 就是「下一步水位」这一个数（标准化后的）")

    # ---- 5. DataLoader ------------------------------------------------
    数据集 = TensorDataset(torch.from_numpy(X), torch.from_numpy(y))
    加载器 = DataLoader(数据集, batch_size=64, shuffle=True,
                        drop_last=False, num_workers=0)
    # num_workers=0：macOS 上用多进程 DataLoader 有时会和 MPS 抢资源卡住，
    # 小数据量下 0 就够了。等数据真的很大再考虑 >0。

    # ---- 6. 训练（目标：把训练 loss 压到接近 0）----------------------
    print("\n" + "-" * 78)
    print(f"过拟合小样本：{轮数} 轮，Adam lr=3e-3，损失=MSE")
    print("-" * 78)
    损失函数 = nn.MSELoss()
    优化器 = torch.optim.Adam(模型.parameters(), lr=3e-3)

    历史 = []
    for 轮 in range(1, 轮数 + 1):
        模型.train()
        本轮 = 0.0
        for xb, yb in 加载器:
            xb = xb.to(设备)
            yb = yb.to(设备)

            # 标准四步，顺序不能乱：
            #  ① 清空上一步的梯度（PyTorch 默认会累加！漏了这句梯度会越来越大）
            优化器.zero_grad()
            #  ② 前向
            预测 = 模型(xb)
            #  ③ 算损失
            损失 = 损失函数(预测, yb)
            #  ④ 反向传播 + 更新
            损失.backward()
            优化器.step()

            本轮 += 损失.item() * len(xb)
        本轮 /= len(数据集)
        历史.append(本轮)

        if 轮 == 1 or 轮 % 30 == 0:
            rmse_m = np.sqrt(本轮) * sd
            print(f"  第 {轮:>3} 轮   train MSE = {本轮:.6f}   "
                  f"≈ RMSE {rmse_m:.4f} m")

    最终MSE = 历史[-1]
    最终RMSE = np.sqrt(最终MSE) * sd

    # ---- 7. 判据 ------------------------------------------------------
    print("\n" + "=" * 78)
    print("体检结论")
    print("=" * 78)
    print(f"训练 MSE 从 {历史[0]:.4f} 降到 {最终MSE:.6f}")
    print(f"折算真实误差: RMSE ≈ {最终RMSE:.4f} m")
    if 最终MSE < 0.005:
        print("✅ 能压到接近 0 —— 模型容量够、管道通、梯度能回传。")
        print("   接下来 loss 变差只可能是【泛化】问题，不是代码问题。")
    else:
        print("❌ 压不下去 —— 别调超参，先查管道：dtype / 形状 / 设备 / 学习率。")

    # 保存权重（数据目录被 gitignore 排除，不进仓库）
    torch.save(模型.state_dict(), OUTDIR / "过拟合_小样本权重.pt")
    print(f"\n已保存权重: {(OUTDIR / '过拟合_小样本权重.pt').relative_to(BASE.parent)}")

    # ---- 8. 画 loss 曲线 ---------------------------------------------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Arial Unicode MS"]
    plt.rcParams["axes.unicode_minus"] = False

    图, 轴 = plt.subplots(figsize=(9, 4.6), layout="constrained")
    轴.plot(range(1, 轮数 + 1), 历史, lw=1.6, color="#1f77b4")
    轴.set_yscale("log")
    轴.axhline(0.005, color="gray", ls="--", lw=1, label="判据线 MSE=0.005")
    轴.set_xlabel("训练轮次 (epoch)")
    轴.set_ylabel("训练 MSE（对数刻度）")
    轴.set_title(f"过拟合 600 个样本：loss 从 {历史[0]:.4f} 降到 {最终MSE:.5f}")
    轴.legend()
    图.savefig(BASE / "过拟合检查.png", dpi=140)
    print(f"已保存图: {(BASE / '过拟合检查.png').relative_to(BASE.parent)}")

    print("\n" + "=" * 78)
    print("Step 5 完成。下一步: step6_训练.py —— 用全部训练段 + 验证集 + 早停")
    print("=" * 78)


if __name__ == "__main__":
    main()
