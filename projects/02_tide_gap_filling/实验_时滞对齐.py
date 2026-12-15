# -*- coding: utf-8 -*-
"""
============================================================
实验：邻站「时滞对齐」是否改善整块补全
============================================================

【假设】
  Step 9 的三通道把 van1 / Astoria 的残差和 Lview「按同一钟表时刻」拼在一起。
  但同一个潮波到达三个站的时间不同（沿程相位滞后），
  于是同一时刻三个通道装的是「潮波的不同部位」。
  如果把邻站序列按相位差平移，让三个通道对齐到同一潮相位，
  模型或许更容易学到「这次潮有多大」这种共同信息。

【对照设计（这是重点）】
  唯一变量 = 邻站序列是否平移。
  其余全部锁死：同一份数据、同一个模型结构、同一组超参、
  同一个随机种子、同一个训练/验证/测试切分（按时间，不是随机）。
  复用 step9 的训练与评估函数本体，避免"重写一遍"引入差异。

  ① 原样      ：shift(Astoria)=0，shift(van1)=0          ← 复现 0.477
  ② 解析对齐  ：用调和分析拟合出的 M2 相位差定平移量（双向）
  ③ 仅因果    ：只延后 Astoria（上游 van1 需要"预支未来"才能对齐，这里不预支）
  ④ 互相关对齐：在训练段上用互相关搜最优平移量（数据驱动，不看测试集）

  每个方案跑 3 个种子（9 / 10 / 11），报均值 ± 标准差。
  ★ 单个种子差 0.01 毫无意义——本项目的种子噪声就在 0.5–2 个百分点量级。

【评估口径】
  长缺口考卷（8 段，720–2184 h），RMSE / MAE / R²，与 Step 9 完全一致。
============================================================
"""

import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

BASE = Path(__file__).resolve().parent
OUTDIR = BASE / "数据"
sys.path.insert(0, str(BASE))

spec = importlib.util.spec_from_file_location("s9", BASE / "step9_整块补全.py")
s9 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(s9)

from src.baselines import 基线_调和分析
from src.metrics import 评估
from src.models import 模型配置, 潮位LSTM, 统计参数量, 选择设备

L, H_MAX = s9.L, s9.H_MAX
随机种子表 = [9, 10, 11]
M2周期 = 12.4206012


# ---------------------------------------------------------------- 工具
def 平移(序列, 小时, 步长h=1.0):
    """
    把序列在时间轴上平移。**正数 = 延后（往右移）**，负数 = 提前。

    为什么要用 np.interp 而不是 np.roll：
      2.71 h 不是整数格点。np.roll 只能整格滚，会引入 0.71 h 的粗误差，
      而 0.71 h 相当于 M2 周期的 5.7°，相位对不齐就白做了。
      np.interp 在线性插值下可以给任意小数位移，代价是轻微平滑（可接受）。
    """
    下标 = np.arange(len(序列), dtype=float)
    取点 = 下标 - 小时 / 步长h            # 延后 2.71h → 取 2.71h 之前的值
    好 = ~np.isnan(序列)
    出 = np.full(len(序列), np.nan)
    有效 = (取点 >= 0) & (取点 <= len(序列) - 1 - 1e-9)
    出[有效] = np.interp(取点[有效], 下标[好], 序列[好])
    return 出


def 拟合M2相位(序列, 时间):
    """
    只拟合 [常数, 线性趋势, cos(M2), sin(M2)] 四列，取 M2 相位。
    写 x = a·cos(ωt) + b·sin(ωt) = R·cos(ωt − θ)，θ = atan2(b, a)。
    峰值出现在 ωt = θ 处 → 峰值时刻 = θ/ω。
    """
    秒 = (时间 - 时间[0]) / np.timedelta64(1, "s")
    w = 2 * np.pi / (M2周期 * 3600.0)
    好 = ~np.isnan(序列)
    设计 = np.column_stack([np.ones(好.sum()), 秒[好] / 86400.0,
                          np.cos(w * 秒[好]), np.sin(w * 秒[好])])
    系数, *_ = np.linalg.lstsq(设计, 序列[好], rcond=None)
    a, b = 系数[2], 系数[3]
    return float(np.hypot(a, b)), float(np.arctan2(b, a))


def 互相关最优平移(目标, 邻站, 起, 止, 范围=8.0, 步=0.05):
    """在训练段上（只用 起:止）扫平移量，取与目标残差相关系数最大的那个。"""
    目标段 = 目标[起:止]
    最好, 最好s = -np.inf, 0.0
    for s in np.arange(-范围, 范围 + 1e-9, 步):
        移段 = 平移(邻站, s)[起:止]
        好 = ~np.isnan(移段) & ~np.isnan(目标段)
        if 好.sum() < 1000:
            continue
        r = np.corrcoef(移段[好], 目标段[好])[0, 1]
        if r > 最好:
            最好, 最好s = r, float(s)
    return 最好s, float(最好)


# ---------------------------------------------------------------- 主流程
def main():
    print("=" * 78)
    print("实验  邻站时滞对齐 × 整块补全")
    print("=" * 78, flush=True)

    设备 = 选择设备()

    zt = np.load(OUTDIR / "水位_主表.npz")
    t_arr = zt["time"]
    N = len(t_arr)

    dz = np.load(OUTDIR / "缺损_长缺口.npz")
    x_true, x_obs, mask = dz["x_true"], dz["x_obs"], dz["mask"]

    print("\n[1] 潮汐分解（与 Step 9 同口径）", flush=True)
    潮汐 = 基线_调和分析(t_arr, x_obs, verbose=False)
    r本 = x_obs - 潮汐
    全潮本 = 基线_调和分析(t_arr, zt["Lview"], verbose=False)
    r本全 = zt["Lview"] - 全潮本

    邻原 = {}
    for 站 in ["van1", "Astoria"]:
        邻原[站] = zt[站] - 基线_调和分析(t_arr, zt[站], verbose=False)

    # ---- 解析时滞：用全序列拟合 M2，算相对 Lview 的峰值时差 ----
    print("\n[2] M2 相位差（全序列拟合，仅用于定平移量）")
    _, θ本 = 拟合M2相位(zt["Lview"], t_arr)
    解析 = {}
    for 站 in ["van1", "Astoria"]:
        R, θ = 拟合M2相位(zt[站], t_arr)
        # 峰值时刻差 → 要把它对齐到 Lview，需要平移的时数（正=延后）
        差h = -(θ - θ本) / (2 * np.pi) * M2周期
        解析[站] = 差h
        print(f"    {站:<8} 振幅 {R:.3f} m  相位 {np.degrees(θ):+7.1f}°  "
              f"→ 需平移 {差h:+.2f} h  （正=延后）", flush=True)

    # ---- 互相关：只用训练段（2003–2006）估计，绝不碰测试段 ----
    b1 = int(np.searchsorted(t_arr, np.datetime64("2007-01-01")))
    b2 = int(np.searchsorted(t_arr, np.datetime64("2008-01-01")))
    print(f"\n[3] 互相关搜最优平移（仅训练段 0:{b1}，即 2003–2006）")
    互相关 = {}
    for 站 in ["van1", "Astoria"]:
        最好s, r = 互相关最优平移(r本全, 邻原[站], 0, b1)
        互相关[站] = 最好s
        print(f"    {站:<8} 最优平移 {最好s:+.2f} h，相关系数 {r:.4f}", flush=True)

    # ---- 三种通道配置 ----
    # ④（互相关平移）单独跑了会与 ② 几乎重复：数据驱动搜出 van1 −3.00 h、
    # Astoria +2.65 h，与解析值 +2.715 / −2.789 h 只差 0.1–0.2 h，
    # 而 0.2 h 相当于 M2 的 1.7°，对结果没有分辨力。故只保留 ②。
    方案 = [
        ("①原样", {"Astoria": 0.0, "van1": 0.0}, "钟表对齐（Step 9 原样）"),
        ("②解析对齐", 解析.copy(), "按 M2 相位差双向平移"),
        ("③仅因果", {"Astoria": 解析["Astoria"], "van1": 0.0}, "只延后 Astoria，不预支 van1"),
    ]

    结果 = {}
    明细 = []
    记 = OUTDIR / "实验_时滞对齐结果.json"

    for 名, 移, 说明 in 方案:
        print("\n" + "=" * 78)
        print(f"[4] {名}：{说明}")
        print(f"    平移量 Astoria {移['Astoria']:+.2f} h / van1 {移['van1']:+.2f} h")
        print("=" * 78, flush=True)

        # 通道定义：本站不变，邻站按平移量改
        通道 = {"Lview": r本, "van1": 平移(邻原["van1"], 移["van1"]),
                "Astoria": 平移(邻原["Astoria"], 移["Astoria"])}
        原始 = [通道["Lview"], 通道["van1"], 通道["Astoria"]]

        mus = [np.nanmean(c[:b1]) for c in 原始]
        sds = [np.nanstd(c[:b1]) for c in 原始]
        标 = [(c - m) / s for c, m, s in zip(原始, mus, sds)]
        mu, sd = mus[0], sds[0]

        训X, 训Y = s9.造块样本(标, 0, b1, s9.采样步长)
        验X, 验Y = s9.造块样本(标, b1, b2, s9.采样步长)
        print(f"    训练 {len(训X):,} / 验证 {len(验X):,} 样本", flush=True)

        长段 = s9.找缺口段(mask)
        长起 = np.array([s for s, _ in 长段])
        长长 = np.array([l for _, l in 长段])

        for 种子 in 随机种子表:
            torch.manual_seed(种子)
            np.random.seed(种子)
            训载 = DataLoader(TensorDataset(torch.from_numpy(训X), torch.from_numpy(训Y)),
                              s9.批量, shuffle=True)
            验载 = DataLoader(TensorDataset(torch.from_numpy(验X), torch.from_numpy(验Y)),
                              s9.批量, shuffle=False)
            配置 = 模型配置(输入特征=3, 隐藏维度=64, 层数=2, dropout=0.1, 输出维度=H_MAX)
            模型 = 潮位LSTM(配置).to(设备)
            t0 = time.time()
            训史, 验史, 最优轮, 最优 = s9.训练(模型, 训载, 验载, 设备)

            补长, 残长 = s9.块补全(模型, 潮汐, 标, 原始, 长起, 长长, mu, sd, 设备)
            长整 = s9.展开(长起, 长长, 补长, N)
            m = 评估(x_true, 长整, mask)

            # 逐段 RMSE：看改善是不是只在个别段
            逐段 = []
            for s, l in 长段:
                逐段.append(float(np.sqrt(np.mean((长整[s:s + l] - x_true[s:s + l]) ** 2))))

            行 = {"方案": 名, "种子": 种子, "rmse": m.rmse, "mae": m.mae,
                  "mape": m.mape, "r2": m.r2, "最优轮": 最优轮,
                  "验证MSE": 最优, "耗时s": round(time.time() - t0, 1),
                  "逐段RMSE": 逐段,
                  "平移": 移}
            明细.append(行)
            结果.setdefault(名, []).append(m.rmse)
            print(f"    ✓ 种子 {种子}: RMSE {m.rmse:.4f}  MAE {m.mae:.4f}  "
                  f"R² {m.r2:.3f}  最佳轮 {最优轮}  ({行['耗时s']}s)", flush=True)

            with open(记, "w", encoding="utf-8") as f:
                json.dump({"解析": 解析, "互相关": 互相关, "明细": 明细},
                          f, ensure_ascii=False, indent=2)

    # ---- 汇总 ----
    print("\n" + "=" * 78)
    print("[5] 汇总（长缺口考卷，8 段 720–2184 h，3 个种子）")
    print("=" * 78)
    print(f"{'方案':<16}{'RMSE 均值':>12}{'标准差':>10}{'vs 原样':>10}"
          f"{'MAE 均值':>11}{'R² 均值':>10}")
    print("-" * 78)
    基 = np.mean(结果["①原样"])
    for 名, _, _ in 方案:
        v = np.array(结果[名])
        mae = np.mean([r["mae"] for r in 明细 if r["方案"] == 名])
        r2 = np.mean([r["r2"] for r in 明细 if r["方案"] == 名])
        print(f"{名:<16}{v.mean():>12.4f}{v.std(ddof=1):>10.4f}"
              f"{v.mean() - 基:>+10.4f}{mae:>11.4f}{r2:>10.3f}")
    print("-" * 78)
    print("注：标准差是 3 个种子的离散度；差值的绝对值小于种子标准差时，"
          "不能算改善。")

    # 逐段对比：原样 vs 最好的方案
    最好名 = min(结果, key=lambda k: np.mean(结果[k]))
    print(f"\n[6] 逐段 RMSE：{最好名} vs ①原样（3 种子均值）")
    print(f"{'段':<4}{'长度h':>8}{'原样':>10}{最好名:>16}{'差值':>10}")
    print("-" * 78)
    for i, (s, l) in enumerate(s9.找缺口段(mask)):
        a = np.mean([r["逐段RMSE"][i] for r in 明细 if r["方案"] == "①原样"])
        b = np.mean([r["逐段RMSE"][i] for r in 明细 if r["方案"] == 最好名])
        标记 = "  ✓" if b < a else ""
        print(f"{i + 1:<4}{l:>8}{a:>10.4f}{b:>16.4f}{b - a:>+10.4f}{标记}")

    赢 = sum(1 for i in range(len(s9.找缺口段(mask)))
            if np.mean([r["逐段RMSE"][i] for r in 明细 if r["方案"] == 最好名])
            < np.mean([r["逐段RMSE"][i] for r in 明细 if r["方案"] == "①原样"]))
    print(f"\n  {最好名} 在 {赢}/8 段上优于原样")

    with open(记, "w", encoding="utf-8") as f:
        json.dump({"解析": 解析, "互相关": 互相关, "明细": 明细,
                   "汇总": {k: {"均值": float(np.mean(v)),
                                "标准差": float(np.std(v, ddof=1))}
                            for k, v in 结果.items()}},
                  f, ensure_ascii=False, indent=2)
    print(f"\n已保存 {记}")
    print("\n" + "=" * 78)
    print("实验完成。")
    print("=" * 78)


if __name__ == "__main__":
    main()
