# -*- coding: utf-8 -*-
"""
src.metrics —— 评估指标（可复用模块）

【为什么要单独抽一个文件，而不是每个脚本里都写一遍】
  在 step3 里算过一次 RMSE，到 step6 还要算，到 step8 还要算。
  如果三处各写一份，某天你发现公式错了（比如忘了开根号），
  就得改三处，而且很容易漏掉一处 —— 于是两个脚本给出不同的结论，
  你还以为是模型的问题。这种坑非常难查。

  正确做法：一份实现，多处 import。这也叫 DRY（Don't Repeat Yourself）。
  但 DRY 不是越早越好：一开始你不确定逻辑长什么样，就先写在一个脚本里；
  等它被用到第二次、形态稳定了，再抽出来。本模块就是这么来的。

【工程写法要点（对照看代码）】
  1. 模块顶部一段 docstring，说清"这个模块解决什么问题"，而不是"这是什么文件"。
  2. from __future__ import annotations：让类型标注可以写成现代写法，
     并且不产生运行时开销。Python 3.7+ 都应该加这一行。
  3. __all__ 声明"对外暴露的名字"，读者一眼知道该 import 什么。
  4. 用 dataclass 表示一组相关指标，而不是返回一个 dict：
       - dict 里写错 key（"rmse" 写成 "RMSE"）只有运行时才报错；
       - dataclass 写错字段名，编辑器和类型检查器当场就标红。
  5. 函数签名带类型标注 + docstring 说明参数、返回、异常假设。
     这不是形式主义：半年后回来的那个人（就是你自己）靠它回忆。
  6. 用 assert / ValueError 把"不该发生的输入"挡在门口，
     而不是让它悄悄算出一个 NaN 结果。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["指标", "评估", "峰谷指标", "逐周期峰值", "调和差异", "调和拟合",
           "调和一致性", "分潮周期"]


@dataclass(frozen=True)
class 指标:
    """
    一组回归评估指标。

    frozen=True 表示创建后不可修改 —— 指标是"计算结果"，不该被随手改。
    """

    rmse: float          # 均方根误差，单位与数据同（本项目是米）
    mae: float           # 平均绝对误差
    mape: float          # 平均绝对百分比误差，单位 %
    r2: float            # 决定系数，1 完美，0 等价于"直接猜均值"
    n: int               # 实际参与计算的样本数
    smape: float = float("nan")   # 对称平均绝对百分比误差，单位 %

    def 格式化(self) -> str:
        return (f"RMSE={self.rmse:.3f}  MAE={self.mae:.3f}  "
                f"MAPE={self.mape:.1f}%  SMAPE={self.smape:.1f}%  "
                f"R²={self.r2:.3f}  (n={self.n})")


def 评估(真值: np.ndarray, 预测: np.ndarray,
         考卷掩码: np.ndarray | None = None) -> 指标:
    """
    计算 RMSE / MAE / MAPE / R²。

    Parameters
    ----------
    真值 : np.ndarray
        完整真值（补全任务里就是 x_true）。
    预测 : np.ndarray
        模型或基线的预测值，形状需与真值一致。
    考卷掩码 : np.ndarray | None
        布尔数组，True 表示"这一格是观测、保留"，False 表示"这一格是被挖掉的考题"。
        传入时【只在不含 mask 的位置上】算误差。
        这一步极其关键：如果误把保留点也算进去，分数会好得离谱，
        因为那些点模型根本什么都没做（它们本来就是观测值）。
        传 None 表示对全部点评估。

    Returns
    -------
    指标

    Notes
    -----
    MAPE 要求真值不为 0。本项目水位最小 0.18 m，安全。
    若你的数据可能出现 0，请改用 SMAPE 或在分母上加一个极小量。
    """
    真值 = np.asarray(真值, dtype=float)
    预测 = np.asarray(预测, dtype=float)
    if 真值.shape != 预测.shape:
        raise ValueError(f"形状不一致: 真值{真值.shape} vs 预测{预测.shape}")

    if 考卷掩码 is not None:
        考卷掩码 = np.asarray(考卷掩码, dtype=bool)
        if 考卷掩码.shape != 真值.shape:
            raise ValueError(f"掩码形状不一致: {考卷掩码.shape} vs {真值.shape}")
        取 = ~考卷掩码
        真值, 预测 = 真值[取], 预测[取]

    # 预测里可能有 NaN（比如某些基线在边界外无法外推），先把这些点剔掉
    有效 = ~np.isnan(预测) & ~np.isnan(真值)
    if not 有效.any():
        raise ValueError("没有任何有效点可以评估")
    真值, 预测 = 真值[有效], 预测[有效]

    误差 = 预测 - 真值
    return 指标(
        rmse=float(np.sqrt(np.mean(误差 ** 2))),
        mae=float(np.mean(np.abs(误差))),
        mape=float(np.mean(np.abs(误差) / np.abs(真值)) * 100),
        r2=float(1 - np.sum(误差 ** 2) / np.sum((真值 - 真值.mean()) ** 2)),
        n=int(len(真值)),
        # SMAPE：分母用 (|真值| + |预测|)/2 而不是 |真值|。
        # 为什么要多这一个指标：MAPE 在真值接近 0 时会炸（本项目水位最低 0.18 m 侥幸没炸），
        # 而且 MAPE 对"低估"和"高估"不对称。SMAPE 有界在 0–200%，可以跨数据集比较。
        # 但它也有反直觉的地方：预测=0 时 SMAPE 恒为 200%，所以不能只看它。
        smape=float(np.mean(2 * np.abs(误差) /
                            (np.abs(真值) + np.abs(预测) + 1e-12)) * 100),
    )


# ============================================================
# 第二部分：只看"潮汐像不像"的指标
#
# RMSE 是个"平均"指标：它会把"整段都差一点点"和"相位错 2 小时"
# 打成相近的分数。但对潮位补全来说，这两件事的性质完全不同 ——
# 后者意味着补出来的高低潮时刻错位，工程上不可接受（比如影响通航窗口）。
# 所以除 RMSE 外还要单独看三件事：
#   ① 逐周期高水位：找了没找到、晚了多久、幅值差多少
#   ② 潮差（高低潮之差）：整段振幅对不对
#   ③ 调和一致性：把补全段做调和分析，M2/K1 的振幅与相位是否还在真值附近
# ============================================================

# 主要分潮的周期（小时）。M2 是半日潮主分潮，K1 是全日潮主分潮，
# S2 是太阳半日潮（和 M2 拍出大小潮），O1 是太阳日潮，M4 是 M2 的浅水分潮。
分潮周期 = {"M2": 12.4206, "S2": 12.0, "N2": 12.6583,
            "K1": 23.9345, "O1": 25.8193, "M4": 6.2103}


@dataclass(frozen=True)
class 峰谷指标:
    """逐周期高水位的三个数。"""

    匹配率: float          # 真值的高水位里，多大比例能在 ±3 h 内找到对应的预测峰
    时刻偏差_h: float      # 匹配上的那些峰，|Δt| 的中位数（小时）
    幅值相对误差: float    # 匹配上的那些峰，|Δ幅值| / 拟合潮差 的中位数

    def 格式化(self) -> str:
        return (f"匹配率={self.匹配率 * 100:.1f}%  Δt中位={self.时刻偏差_h:.2f} h  "
                f"峰幅误差={self.幅值相对误差 * 100:.1f}%")


def 逐周期峰值(真值: np.ndarray, 预测: np.ndarray, dt_h: float = 1.0,
               最大偏移_h: float = 3.0) -> 峰谷指标:
    """
    在一段缺口上，逐个潮周期比较高水位（high water）。

    做法：先在真值上找局部极大（间隔至少 8 h，突出度至少 1/4 潮差），
    再为每个真值峰在 ±最大偏移_h 内找最近的预测峰 —— 找到了才算"匹配"。
    这样"错了半个周期"不会被算成"只差几小时"，而是直接算没匹配上。

    ★ 归一化尺度为什么不用 max−min：河口水位里混着径流/季节信号，
      某一段的极差可能被一次洪水顶到 3 m 以上，而真正的潮差只有 1 m 左右。
      用 max−min 归一化会把"潮汐错误"和"低频信号没预测到"混在一起。
      这里改用【真值窗口内拟合出的潮汐振幅】作尺度：潮差 ≈ 2×(A_M2 + A_S2)。

    注意：本函数只对【单段连续缺口】有意义。整段序列上找峰会跨过缺口边界，
    把边界处的假峰也算进去，所以调用方必须切片后再传。
    """
    from scipy.signal import find_peaks

    真值 = np.asarray(真值, dtype=float)
    预测 = np.asarray(预测, dtype=float)
    if 真值.shape != 预测.shape:
        raise ValueError(f"形状不一致: {真值.shape} vs {预测.shape}")

    t_h = np.arange(len(真值), dtype=float) * dt_h
    拟合 = 调和拟合(真值, t_h, ("M2", "S2"))
    潮差 = 2.0 * (拟合["M2"][0] + 拟合["S2"][0])
    if 潮差 < 1e-6:      # 退化情形（整段平坦），峰值指标没有意义
        return 峰谷指标(float("nan"), float("nan"), float("nan"))

    真峰, _ = find_peaks(真值, distance=max(1, int(8 / dt_h)), prominence=0.25 * 潮差)
    假峰, _ = find_peaks(预测, distance=max(1, int(8 / dt_h)), prominence=0.25 * 潮差)

    if len(真峰) == 0 or len(假峰) == 0:
        return 峰谷指标(float("nan"), float("nan"), float("nan"))

    容差 = int(round(最大偏移_h / dt_h))
    匹配, 偏差, 幅差 = 0, [], []
    for i in 真峰:
        窗口 = 假峰[np.abs(假峰 - i) <= 容差]
        if len(窗口) == 0:
            continue
        j = 窗口[np.argmin(np.abs(窗口 - i))]
        匹配 += 1
        偏差.append(abs(j - i) * dt_h)
        幅差.append(abs(预测[j] - 真值[i]) / 潮差)

    return 峰谷指标(
        匹配率=匹配 / len(真峰),
        时刻偏差_h=float(np.median(偏差)) if 偏差 else float("nan"),
        幅值相对误差=float(np.median(幅差)) if 幅差 else float("nan"),
    )


@dataclass(frozen=True)
class 调和差异:
    """两个分潮的振幅比与相位差。理想值：振幅比 1、相位差 0。"""

    M2振幅比: float
    M2相位差_deg: float
    K1振幅比: float
    K1相位差_deg: float

    def 格式化(self) -> str:
        return (f"M2 振幅×{self.M2振幅比:.3f} 相位{self.M2相位差_deg:+.1f}°  |  "
                f"K1 振幅×{self.K1振幅比:.3f} 相位{self.K1相位差_deg:+.1f}°")


def 调和拟合(x: np.ndarray, t_h: np.ndarray,
             分潮: tuple[str, ...] = ("M2", "S2", "K1", "O1", "M4")) -> dict:
    """
    最小二乘拟合固定分潮，返回每个分潮的 (振幅, 相位角°)。

    模型写成 x(t) = Σ [a·cos(ωt) + b·sin(ωt)] + c
      ⇒ 振幅 R = √(a²+b²)，相位 φ = atan2(b, a)
    要求 t_h 是【从某个固定时刻起算的小时数】，且同一段序列里必须一致 ——
    否则两段序列的相位差没有意义（这是个非常容易犯的错）。
    """
    x = np.asarray(x, dtype=float)
    t = np.asarray(t_h, dtype=float)
    有效 = ~np.isnan(x)
    if 有效.sum() < 4 * len(分潮) + 2:
        raise ValueError(f"样本太少（{有效.sum()} 个），拟合 {len(分潮)} 个分潮不可靠")
    tt = t[有效]
    列 = [np.ones(有效.sum())]
    for 名 in 分潮:
        ω = 2 * np.pi / 分潮周期[名]
        列 += [np.cos(ω * tt), np.sin(ω * tt)]
    A = np.column_stack(列)
    系数, *_ = np.linalg.lstsq(A, x[有效], rcond=None)

    结果 = {}
    for i, 名 in enumerate(分潮):
        a, b = 系数[1 + 2 * i], 系数[2 + 2 * i]
        结果[名] = (float(np.hypot(a, b)),
                   float(np.degrees(np.arctan2(b, a)) % 360.0))
    return 结果


def 调和一致性(真值: np.ndarray, 预测: np.ndarray, t_h: np.ndarray,
               分潮: tuple[str, ...] = ("M2", "S2", "K1", "O1", "M4")) -> 调和差异:
    """
    分别拟合真值与预测，比较 M2 / K1 的振幅比与相位差。

    相位差做卷绕到 (−180, 180]，否则 359° 与 1° 会被算成差 358°。
    """
    真 = 调和拟合(真值, t_h, 分潮)
    预 = 调和拟合(预测, t_h, 分潮)

    def 卷绕(d):
        return float((d + 180.0) % 360.0 - 180.0)

    return 调和差异(
        M2振幅比=预["M2"][0] / 真["M2"][0] if 真["M2"][0] > 0 else float("nan"),
        M2相位差_deg=卷绕(预["M2"][1] - 真["M2"][1]),
        K1振幅比=预["K1"][0] / 真["K1"][0] if 真["K1"][0] > 0 else float("nan"),
        K1相位差_deg=卷绕(预["K1"][1] - 真["K1"][1]),
    )
