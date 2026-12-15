# -*- coding: utf-8 -*-
"""
============================================================
Step 4：滑窗数据集 —— 时序数据最不能踩的那个坑
============================================================

【这一步在整条流水线里的位置】
  干净序列 → 考卷 → 基线 → 【切成模型能吃的样本】 → 模型 → 训练
  这一步是"数据工程"，工作量占整个项目的一半，但代码往往最短。

【本步要掌握的知识点】

  ★ 知识点 1：什么是"滑窗"（sliding window）
      模型不能一次吃 61368 个数，它吃的是"一个窗口"。
      滑窗就是拿一根长度为 L 的尺子，沿时间轴一格一格往前挪：

          时间 →  1  2  3  4  5  6  7  8 ...
          窗口1 [1 2 3 4] → 预测 5
          窗口2   [2 3 4 5] → 预测 6     （stride=1，每次挪一格）
          窗口3     [3 4 5 6] → 预测 7

      两个核心参数：
          L = lookback，历史窗口长度（本例 336 小时 = 14 天，
              正好覆盖 336/12.42 ≈ 27 个潮周期 —— 必须至少包含几个完整周期，
              否则模型根本看不出"周期"这件事）
          H = horizon，要预测的步数（本例 1 步，滚动预测时逐点推进）
          stride = 挪几格（1 表示最密，重叠最多）

  ★ 知识点 2：numpy 里怎么高效切窗口
      朴素写法是 for 循环逐片复制，35000 次循环 × 每次复制 336 个数，
      慢而且占内存。正确做法是用 np.lib.stride_tricks.sliding_window_view：
      它返回的是一个【视图】（view），不复制数据，只是改了"读取的步长"，
      所以 35000 个窗口也只占原始数组那么点内存。
      这是 numpy 里很重要的一个概念：视图 vs 副本。

  ★ 知识点 3：为什么"时序不能随机 shuffle" —— 请把这句话说准确
      常见说法是"时序不能 shuffle"，但严格讲，这里有两件不同的事：

      (a) 不能随机【切分】train/val/test —— 这条是铁律，没有例外。
          原因：随机切分会让训练集里包含测试时刻的前后邻居。
          模型在训练时"见过"测试点前后的水位，等于提前看了答案。
          这种泄漏不会报错、不会掉指标，只会让你在论文里写下一个
          自己都无法复现的漂亮数字。

      (b) 在训练集【内部】打乱 batch 顺序 —— 这个通常可以做，甚至有益。
          因为每个样本是一个自包含的窗口，打乱 batch 能让梯度更新更稳。
          唯一例外是模型带"跨样本状态"（比如有状态的 RNN，state 会传递），
          或者你用了依赖顺序的优化器。

      → 所以准确的说法是：**禁止跨时间段的随机切分，允许段内打乱批次。**
        你之前记的那句"时序不能 shuffle"，指的就是 (a)。

  ★ 知识点 4：purge / embargo（切分边界要挖掉一条缝）
      即使你按时间切了，还有一个隐蔽问题：训练段最后一个窗口的历史，
      和验证段第一个窗口的历史，在时间上几乎挨着。
      金融里叫"purge"，做法是在边界处丢掉 L 个点，让两段的窗口
      【历史完全不重叠】。本步的做法更彻底：要求每个窗口的历史
      必须整个落在自己所在的那一段里 —— 这样自动就 purge 了。

  ★ 知识点 5：标准化的泄漏
      标准化要用 mean/std。这两个数必须【只用训练段算】。
      如果拿全序列算，验证/测试段的均值和方差信息就被"偷"进了预处理里，
      这叫数据泄漏（data leakage），是最常见也最难自查的错误之一。
      注意：算出 train 的 mean/std 之后，是可以用它去变换 val/test 的 ——
      这不叫泄漏，因为生产环境里你也只会有训练期的统计量。

【本步产出】
  1. 监督式单步预测数据集（训练/验证/测试，按时间切、边界 purge）
  2. 一个"泄漏演示"：随机切分 vs 按时间切分，测试点到最近训练样本的时间距离
  3. 补全任务的成对样本：(洞前 L 步) → (洞内全长真值)，供 Step 5 用
============================================================
"""

import numpy as np
import pandas as pd
from pathlib import Path
from numpy.lib.stride_tricks import sliding_window_view

BASE = Path(__file__).resolve().parent
OUTDIR = BASE / "数据"

L = 336          # 历史窗口 = 14 天
H = 1            # 先做单步预测，把数据管道跑通
随机种子 = 42


# ============================================================
# 核心：滑窗切片
# ============================================================
def 滑窗(x, L, H, 段起, 段止, stride=1):
    """
    在 [段起, 段止) 范围内切出 (X, y) 对。

    约束：窗口的历史必须【完全落在段内】。
      即第一个可用的目标点 i 必须满足 i - L >= 段起。
      这自动实现了 purge：训练段末尾的窗口不会"看"到验证段的数据，
      验证段开头的窗口也不会"看"到训练段的尾巴。

    返回：
      X  shape (n, L)  每个样本是 L 步历史
      y  shape (n, H)  紧跟其后的 H 步真值
      idx shape (n,)   每个样本"目标段起始"在原始序列里的下标
                         （后面画图、报错定位都要用它）
    """
    # sliding_window_view 造出来的是视图，不复制内存
    W = sliding_window_view(np.asarray(x, dtype=float), L)   # shape (N-L+1, L)

    起 = max(L, 段起 + L)          # 目标点最早 = 段首 + L
    止 = 段止 - H + 1              # 目标段必须整体在段内
    if 止 <= 起:
        return np.empty((0, L)), np.empty((0, H)), np.empty(0, dtype=int)

    下标 = np.arange(起, 止, stride)
    X = W[下标 - L]                            # 视图切片，仍然是视图
    y = np.stack([x[i:i + H] for i in 下标])    # 目标很短，直接 stack
    # 注意：X 交给 torch 之前必须 .copy()，因为视图本身不拥有内存，
    # 后面做标准化（in-place 运算）会污染原始数组。这是很常见的坑。
    return np.ascontiguousarray(X), y, 下标


def main():
    print("=" * 78)
    print("Step 4  滑窗数据集")
    print("=" * 78)

    z = np.load(OUTDIR / "水位_主表.npz")
    time = z["time"]
    x = z["Lview"].astype(float)      # 用零缺失的 Lview 做数据管道验证
    N = len(x)
    t = pd.to_datetime(pd.Series(time))

    # ---- 1. 按时间切三段（不是按比例乱切）------------------------------
    # 2003-01 ~ 2006-12 训练（4 年）
    # 2007 整年        验证（1 年）
    # 2008-01 ~ 2009-12 测试（2 年）
    b1 = int(np.searchsorted(time, np.datetime64("2007-01-01")))
    b2 = int(np.searchsorted(time, np.datetime64("2008-01-01")))
    段表 = {
        "训练": (0, b1),
        "验证": (b1, b2),
        "测试": (b2, N),
    }
    print(f"序列长度 {N} 点")
    for 名, (s, e) in 段表.items():
        print(f"  {名:<4} {str(t[s])[:10]} → {str(t[e - 1])[:10]}   {e - s:>6} 点")

    # ---- 2. 标准化：只用训练段算统计量 ---------------------------------
    mu = float(np.mean(x[0:b1]))
    sd = float(np.std(x[0:b1]))
    print(f"\n训练段统计量（只在这 4 年上算）: mean={mu:.4f} m, std={sd:.4f} m")
    print("  → 用它变换全序列。这不是泄漏：生产环境里你也只有训练期的统计量。")
    xz = (x - mu) / sd

    # ---- 3. 切三段 ----------------------------------------------------
    数据 = {}
    print(f"\n滑窗参数: L={L} h ({L / 24:.1f} 天), H={H}, stride=1")
    print(f"{'划分':<6}{'样本数':>10}{'X 形状':>18}{'y 形状':>14}")
    print("-" * 78)
    for 名, (s, e) in 段表.items():
        X, y, idx = 滑窗(xz, L, H, s, e, stride=1)
        数据[名] = (X, y, idx)
        print(f"{名:<6}{len(X):>10}{str(X.shape):>18}{str(y.shape):>14}")

    # 自检：X 里不能有 NaN（因为 Lview 零缺失）
    for 名, (X, y, _) in 数据.items():
        assert not np.isnan(X).any() and not np.isnan(y).any(), f"{名} 里有 NaN，说明输入序列不干净"
    print("\n自检: 三个划分的 X/y 均无 NaN ✓")

    # ---- 4. 泄漏演示：随机切 vs 按时间切 -------------------------------
    # 用"测试样本到最近训练样本的时间距离"来量化泄漏程度。
    # 距离越小，说明训练集和测试集在时间上越纠缠。
    print("\n" + "=" * 78)
    print("泄漏演示：随机切分为什么必然作弊")
    print("=" * 78)

    # 随机按 80/20 切全部窗口
    X_all, y_all, idx_all = 滑窗(xz, L, H, 0, N, stride=1)
    rng = np.random.default_rng(随机种子)
    洗 = rng.permutation(len(idx_all))
    n_test = len(idx_all) // 5
    随机测试下标 = idx_all[洗[:n_test]]
    随机训练下标 = idx_all[洗[n_test:]]

    def 最近距离(测, 训):
        训 = np.sort(训)
        pos = np.searchsorted(训, 测)
        pos = np.clip(pos, 1, len(训) - 1)
        d = np.minimum(np.abs(测 - 训[pos - 1]), np.abs(测 - 训[pos]))
        return d

    d_随机 = 最近距离(随机测试下标, 随机训练下标)
    d_时间 = 最近距离(数据["测试"][2], 数据["训练"][2])

    print(f"{'切分方式':<16}{'中位距离(h)':>14}{'90%分位(h)':>14}{'≤L 的比例':>13}")
    print("-" * 78)
    for 名, d in [("随机 80/20", d_随机), ("按时间切", d_时间)]:
        print(f"{名:<16}{np.median(d):>14.1f}{np.percentile(d, 90):>14.1f}"
              f"{(d <= L).mean() * 100:>12.1f}%")
    print("-" * 78)
    print("读法：随机切分时，测试样本的平均邻居就在几小时之外 ——")
    print("      模型训练时见过它前后每一步，测试分数再高也没有意义。")
    print("      按时间切之后，距离拉到了几百小时量级，才是真实的外部世界。")

    # ---- 5. 补全任务的成对样本 ----------------------------------------
    print("\n" + "=" * 78)
    print("补全任务样本：(洞前 L 步) → (洞内全长真值)")
    print("=" * 78)

    for 场景, 最大长 in [("长缺口", 2184), ("短缺口", 144)]:
        zz = np.load(OUTDIR / f"缺损_{场景}.npz")
        x_obs, x_true_, mask = zz["x_obs"], zz["x_true"], zz["mask"]

        # 找出所有缺口段
        段 = []
        起 = None
        for i, v in enumerate(~mask):
            if v and 起 is None:
                起 = i
            elif not v and 起 is not None:
                段.append((起, i - 起))
                起 = None
        if 起 is not None:
            段.append((起, len(mask) - 起))

        n = len(段)
        X_in = np.full((n, L), np.nan)
        Y_out = np.full((n, 最大长), np.nan)
        长度 = np.zeros(n, dtype=int)
        起始 = np.zeros(n, dtype=int)

        for k, (s, 长) in enumerate(段):
            长 = min(长, 最大长)
            if s - L < 0:
                continue        # 前面没有 L 步历史，这个样本作废
            X_in[k] = x_obs[s - L:s]
            Y_out[k, :长] = x_true_[s:s + 长]
            长度[k] = 长
            起始[k] = s

        有效 = 长度 > 0
        X_in, Y_out, 长度, 起始 = X_in[有效], Y_out[有效], 长度[有效], 起始[有效]

        # 自检：输入窗必须是全观测（margin 保证了这一点）
        输入有洞 = np.isnan(X_in).any(axis=1).sum()
        print(f"{场景}: {len(X_in)} 个样本  X_in{str(X_in.shape)}  "
              f"Y_out{str(Y_out.shape)}  输入窗含洞的样本 {输入有洞} 个")
        assert 输入有洞 == 0, "输入窗里不该有洞，说明 margin 设置不够"

        np.savez_compressed(
            OUTDIR / f"补全样本_{场景}.npz",
            X_in=(X_in - mu) / sd,
            Y_out=(Y_out - mu) / sd,
            长度=长度, 起始=起始,
            mu=mu, sd=sd,
        )
        print(f"  → 已保存 补全样本_{场景}.npz")

    # ---- 6. 存监督式数据集 ---------------------------------------------
    np.savez_compressed(
        OUTDIR / "滑窗_监督单步.npz",
        **{f"X_{名}": v[0] for 名, v in 数据.items()},
        **{f"y_{名}": v[1] for 名, v in 数据.items()},
        **{f"idx_{名}": v[2] for 名, v in 数据.items()},
        mu=mu, sd=sd, L=L, H=H,
        time_train=time[段表["训练"][0]:段表["训练"][1]],
    )
    print(f"\n已保存: {(OUTDIR / '滑窗_监督单步.npz').relative_to(BASE.parent)}")

    print("\n" + "=" * 78)
    print("Step 4 完成。下一步: step5_模型.py —— 先搭一个最简单的 LSTM 看能不能跑通")
    print("=" * 78)


if __name__ == "__main__":
    main()
