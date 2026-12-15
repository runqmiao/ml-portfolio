# -*- coding: utf-8 -*-
"""
src.baselines —— 五个基线方法（可复用模块）

【为什么基线也要抽出来】
  Step 3 用它们定标尺，Step 6 还要拿它们和神经网络对比。
  如果留在 step3 里，step6 就只能复制一遍代码 —— 然后哪天你改了
  调和分析的分潮表，两个脚本会给出不同的"基线成绩"，而你还以为
  是模型变了。这是一类极难排查的事故。

【方法清单】
  基线_LOCF      : 前向填充，缺口内是一条水平线
  基线_线性插值   : 缺口内是一条斜线，丢掉全部周期信息
  基线_均值       : 全序列均值，零信息量下限
  基线_气候态     : 同日同时刻的多年平均（潮汐会被异相相消）
  基线_调和分析   : 6 分潮最小二乘，唯一保住潮汐的物理方法

【为什么调和分析是这里最强的一个】
  潮汐是天文引潮力驱动的确定性周期运动：
      h(t) ≈ c + k·t + Σ_i [ A_i cos(ω_i t) + B_i sin(ω_i t) ]
  频率 ω_i 是天文常数（不随时间变），所以解出系数之后，
  这个函数对外推【任意长】的缺口都有效 —— 而插值只能靠端点。

【它的局限，也是本项目的立身之本】
  它只能抓天文潮，抓不到风暴增水 / 上游径流 / 气压效应。
  在 Columbia River（河口站）上，天文潮只解释了约 40% 的方差，
  剩下的 0.44 m 残差正是神经网络该学的部分。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = ["分潮", "基线_LOCF", "基线_线性插值", "基线_均值",
           "基线_气候态", "基线_调和分析", "全部基线",
           "拟合分潮", "调和预测", "设计矩阵"]

# 分潮表：(名字, 周期小时数)。周期是天文常数，写死在这里。
分潮 = [
    ("M2", 12.4206012),   # 主太阴半日分潮，最强的那个，约占一半能量
    ("S2", 12.0000000),   # 主太阳半日分潮
    ("N2", 12.6583475),   # 太阴椭率半日分潮
    ("K1", 23.9344721),   # 赤纬日周分潮
    ("O1", 25.8193387),   # 主太阴日周分潮
    ("M4",  6.2103006),   # 浅水分潮（M2 的二倍频，浅水非线性产生）
]


def 基线_LOCF(x_obs: np.ndarray) -> np.ndarray:
    """前向填充：缺口内是一条水平线。"""
    s = pd.Series(x_obs)
    # ffill 用前一个有效值填；bfill 兜底序列开头就缺的情况（本例不会）
    return s.ffill().bfill().to_numpy()


def 基线_线性插值(x_obs: np.ndarray) -> np.ndarray:
    """
    线性插值：缺口内是一条斜线。

    limit_area='inside' 表示只在两个有效值之间插值，
    不会把两端之外的值外推 —— 这正说明了插值法的根本限制：
    【它没有能力预测，只能连线】。
    """
    s = pd.Series(x_obs)
    return s.interpolate(method="linear", limit_area="inside").ffill().bfill().to_numpy()


def 基线_均值(x_obs: np.ndarray) -> np.ndarray:
    """全序列均值填满缺口，衡量「零信息量」的下限。"""
    return np.full_like(x_obs, np.nanmean(x_obs), dtype=float)


def 基线_气候态(time: np.ndarray, x_obs: np.ndarray) -> np.ndarray:
    """
    气候态：取「同一天（年内第几天）+ 同一钟点」在不同年份的观测均值。

    为什么用 dayofyear + hour 两个键？
      只用 dayofyear 丢掉日内变化；只用 hour 丢掉季节变化。

    为什么它会完全没有潮汐（这不是 bug）：
      M2 的周期是 12.4206 小时而非 12 小时，潮汐相对钟表每天晚约 50 分钟。
      把 7 年里「同一天同一钟点」的值一平均，这 7 个潮汐相位彼此错开 →
      异相相消，潮汐被平均掉了。基线失败的原因本身就是一条物理知识。
    """
    t = pd.to_datetime(pd.Series(time))
    键 = pd.DataFrame({"doy": t.dt.dayofyear, "hour": t.dt.hour, "v": x_obs})
    # transform('mean') 把每个分组的均值广播回原始行
    每格均值 = 键.groupby(["doy", "hour"])["v"].transform("mean").to_numpy()
    # 某些 (doy,hour) 全部被挖掉 → 退回全序列均值
    return np.where(np.isnan(每格均值), np.nanmean(x_obs), 每格均值)


def 设计矩阵(time: np.ndarray, 含趋势: bool = True) -> np.ndarray:
    """
    构造调和分析的设计矩阵：常数 + （可选）线性趋势 + 每个分潮的 cos/sin 对。

    ★ 为什么把它单独抽出来：
      「拟合」和「求值」用的是同一个矩阵。只有一处构造，才不会出现
      "拟合时用 A 矩阵、预测时用 B 矩阵"这种相位错位的隐蔽 bug。

    ★ 为什么趋势项要能关掉：
      线性趋势是"斜率 × 外推时长"。用 3 年数据估出的斜率，外推 4 年，
      误差会被放大成一条斜线 —— 它会把整段水位抬走或压走。
      在因果（只能往前看）场景下，趋势项常常是净负担，必须能关掉。
    """
    t = pd.to_datetime(pd.Series(time))
    小时 = ((t - t.iloc[0]).dt.total_seconds() / 3600.0).to_numpy()

    列 = [np.ones_like(小时)]
    if 含趋势:
        列.append(小时 / 小时.max())
    for _, 周期 in 分潮:
        ω = 2 * np.pi / 周期
        列.append(np.cos(ω * 小时))
        列.append(np.sin(ω * 小时))
    return np.column_stack(列)


def 拟合分潮(time: np.ndarray, x_obs: np.ndarray,
             有效: np.ndarray | None = None,
             含趋势: bool = True) -> np.ndarray:
    """
    最小二乘解出分潮系数 β。

    ★ 参数 `有效` 就是「因果性开关」：
      不给（None）→ 用全序列所有观测拟合 = 非因果，看到了未来；
      给一个布尔掩码（如 time < 缺口起点）→ 只用掩码内的观测 = 因果。

      Step 3 的基线用的是非因果版（大家口径一致，对比公平）；
      Step 8 要验证"能不能上线"，就必须换成因果版，并量化差多少。
    """
    X = 设计矩阵(time, 含趋势)
    可 = ~np.isnan(x_obs)
    if 有效 is not None:
        可 = 可 & 有效
    if 可.sum() <= X.shape[1]:
        raise ValueError("有效观测不足，无法解出分潮系数")
    β, *_ = np.linalg.lstsq(X[可], x_obs[可], rcond=None)
    return β


def 调和预测(β: np.ndarray, time: np.ndarray,
             含趋势: bool = True) -> np.ndarray:
    """给定分潮系数，在任意时间点上求值 —— 所以它能外推任意长的缺口。"""
    return 设计矩阵(time, 含趋势) @ β


def 基线_调和分析(time: np.ndarray, x_obs: np.ndarray,
                 verbose: bool = True,
                 有效: np.ndarray | None = None,
                 含趋势: bool = True) -> np.ndarray:
    """
    6 分潮 + 常数项 + 线性趋势的最小二乘拟合，对全时间轴求值。

    设计矩阵 X 的每一列是一个基函数：
        第 0 列  常数 1          → 平均海平面
        第 1 列  t（归一化）      → 长期趋势
        第 2,3 列 cos/sin(ω_M2 t) → M2 的振幅与相位
        ...

    为什么 cos 和 sin 必须成对？
      任意相位的余弦都能拆成 A cos + B sin，成对之后振幅 √(A²+B²)、
      相位 atan2(-B,A) 都能自由调节，问题化为纯线性最小二乘，可直接 lstsq。
      只用单个余弦只能拟合相位固定为 0 的波。
    """
    β = 拟合分潮(time, x_obs, 有效, 含趋势)
    预测 = 调和预测(β, time, 含趋势)
    if verbose:
        可 = ~np.isnan(x_obs)
        残差 = x_obs[可] - 预测[可]
        解释度 = 1 - np.var(残差) / np.var(x_obs[可])
        print(f"  [调和分析] {len(β)} 个系数；天文潮解释了 "
              f"{解释度 * 100:.1f}% 的方差，剩余残差 std = "
              f"{np.sqrt(np.var(残差)):.3f} m")
    return 预测


def 全部基线(time: np.ndarray, x_obs: np.ndarray) -> dict[str, np.ndarray]:
    """一次跑完五个基线，返回 {名字: 预测数组}。"""
    return {
        "LOCF 前向填充": 基线_LOCF(x_obs),
        "线性插值": 基线_线性插值(x_obs),
        "全序列均值": 基线_均值(x_obs),
        "气候态": 基线_气候态(time, x_obs),
        "调和分析(6分潮)": 基线_调和分析(time, x_obs),
    }
