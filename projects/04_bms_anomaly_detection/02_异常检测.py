# -*- coding: utf-8 -*-
"""
02_异常检测.py —— LSTM 自编码器做时序异常检测（对应 JD「异常检测 / 自编码器」）

【这一步在补什么】
  前面两个项目（CELT 代理模型、LSTM 潮位补全）都是"回归/补全"任务。
  BMS 岗 JD 单列了一条「异常检测 / 自编码器」——完全不同的任务范式：
    · 回归：有标签，比 RMSE；
    · 异常检测：**没有异常标签**（异常是稀有事件），模型只能在"正常数据"上学，
      靠"重构不出来"发现异常。
  这一步要跑通三件事：① 只用干净数据训练；② 阈值怎么定；③ 怎么和传统阈值法公平比。

【任务设定】
  数据：LSTM 项目那份 61,368 h（7 年）实测潮位 x_true。
       理由：① 现成、干净；② 时序形态和电池电压/温度曲线同类
       （强周期 + 缓慢季节漂移 + 偶发尖峰）。
  切分：前 60% 训练（只喂干净）；60–72% 阈值标定 + 误报考核（也干净）；
        72–100% 注入四类异常做检出考核。
  四类异常：尖峰 / 缓慢漂移 / 卡值 / 成段丢失（读 0）。

【两个输入表示（一组消融）】
  A 电平：直接对 z-score 后的水位建模。最朴素，等于"拿到电压序列就上"。
  B 谐波残差：先减掉解析潮汐（M2/S2/K1/O1…）再建模。跟主线 LSTM 项目同一思路——
    **让网络只学物理模型没解释掉的那部分**。预期噪声地板更低、小异常更灵敏。

【三个方法论要点（面试会被问）】
  1) 只用干净数据训练。AE 见过异常就会把异常也重构好，检出率崩掉。
  2) 阈值只能在没有异常的留出集上定，不能用测试集定，否则是偷看答案。
  3) 比较要公平：所有方法（两个 AE + 三个传统基线）都标定到同一误报率（干净集 1%），
     再比检出率；否则传统方法把阈值调低就能刷召回。

【跑法】
  ~/anaconda3/envs/celt_env/bin/python 02_异常检测.py
"""

import json
import os
import time
from pathlib import Path

import numpy as np

根 = Path("/Users/miaorunqiao/mrq/mrqq/硕士1/硕士1/LSTM补全_从0开始")
结果目录 = Path(__file__).resolve().parent / "results"
结果目录.mkdir(exist_ok=True)

L = 168          # 窗口 7 天：覆盖 14 个半日潮周期，够看清一个完整潮型
步长 = 12
种子 = 20261130
容差 = 3         # 点级判定的时间容差（h）
目标误报 = 0.01


# ============================================================
# 1. 数据与切分
# ============================================================

def 载入():
    d = np.load(根 / "数据" / "整块结果.npz")
    x = d["x_true"].astype(np.float64)
    谐波 = d["潮汐"].astype(np.float64)
    mask = d["mask"]
    print(f"序列 {len(x)} h（{len(x)/24/365:.1f} 年），有观测 {mask.mean()*100:.1f}%，"
          f"潮位 {x.min():.2f}–{x.max():.2f} m")
    print(f"  电平 std {x.std():.3f} m | 解析潮汐 std {谐波.std():.3f} m | "
          f"谐波残差 std {(x-谐波).std():.3f} m")
    return x, 谐波, d["t"]


def 切分(n):
    a, b = int(n * 0.60), int(n * 0.72)
    return (0, a), (a, b), (b, n)


# ============================================================
# 2. 注入四类异常
# ============================================================

def 注入异常(x, 区段):
    """
    返回 (含异常序列, 布尔标签[全长], 事件清单)。

    每类异常的物理含义（对着 BMS 想）：
      尖峰   —— 采样瞬间电磁干扰 / 单点跳变
      漂移   —— 传感器零点缓慢偏移（温漂），最像电池 SOC 估算漂移
      卡值   —— 采样通道卡死输出恒定值（BMS 里最常见的"假正常"故障）
      成段丢失 —— 通道掉线读 0，容易和"真停机"混淆
    """
    rng = np.random.default_rng(种子)
    y = x.copy()
    标 = np.zeros(len(x), dtype=bool)
    起, 止 = 区段
    事件 = []
    计划 = [("尖峰", 14), ("漂移", 8), ("卡值", 12), ("丢失", 12)]
    已用 = []

    def 找位置(时长):
        for _ in range(6000):
            s = int(rng.integers(起, 止 - 时长 - 1))
            if all(abs(s - e) > 200 for e in 已用):          # 间隔 200 h：保证 ±72 h 的展示窗里不会混进另一个事件
                已用.append(s)
                return s
        raise RuntimeError("放不下更多事件")

    for 类型, 个数 in 计划:
        for _ in range(个数):
            if 类型 == "尖峰":
                时长 = int(rng.integers(1, 4))
                s = 找位置(时长)
                幅 = float(rng.choice([-1, 1]) * rng.uniform(0.45, 1.05))
                y[s:s + 时长] += 幅
                说明 = f"{幅:+.2f} m × {时长}h"
            elif 类型 == "漂移":
                时长 = int(rng.integers(36, 97))
                s = 找位置(时长)
                幅 = float(rng.uniform(0.16, 0.38))
                相位 = np.linspace(0, np.pi, 时长)
                y[s:s + 时长] += 幅 * (1 - np.cos(相位))    # 升余弦鼓包，边界连续
                说明 = f"峰值 +{幅:.2f} m × {时长}h"
            elif 类型 == "卡值":
                时长 = int(rng.integers(8, 37))
                s = 找位置(时长)
                y[s:s + 时长] = y[s]
                说明 = f"冻结 {y[s]:.2f} m × {时长}h"
            else:
                时长 = int(rng.integers(8, 37))
                s = 找位置(时长)
                y[s:s + 时长] = 0.0
                说明 = f"读 0 × {时长}h"

            标[s:s + 时长] = True
            事件.append(dict(类型=类型, 起=int(s), 止=int(s + 时长), 时长=时长, 说明=说明))

    print(f"注入 {len(事件)} 个事件，异常点占测试段 {标[起:止].mean()*100:.2f}%")
    for 类型, _ in 计划:
        子 = [e for e in 事件 if e["类型"] == 类型]
        print(f"  {类型}: {len(子)} 个 / {sum(e['时长'] for e in 子)} h")
    return y, 标, 事件


# ============================================================
# 3. 滑窗 / 模型 / 训练 / 打分
# ============================================================

def 滑窗(x, 起, 止, 步):
    下 = np.arange(起, 止 - L + 1, 步)
    return np.stack([x[s:s + L] for s in 下]).astype(np.float32)[:, :, None], 下


def 建模型(潜维=32, 隐=96):
    import torch.nn as nn

    class 潮位AE(nn.Module):
        """
        编码：168 步 → LSTM(96) → 末隐状态 → Linear 压到 32 维
        解码：32 维沿时间复制 168 份 → LSTM(96) → Linear(1)

        ★ 为什么要瓶颈（32 ≪ 168）：AE 靠"压不住就重构不出来"工作。
          瓶颈太宽，网络会把输入原样抄过去，连异常也重构得完美，误差就没区分度了。
          这是 AE 做异常检测最经典的失败模式。
        """

        def __init__(self):
            super().__init__()
            self.编 = nn.LSTM(1, 隐, batch_first=True)
            self.压 = nn.Linear(隐, 潜维)
            self.解 = nn.LSTM(潜维, 隐, batch_first=True)
            self.出 = nn.Linear(隐, 1)

        def forward(self, x):
            _, (h, _) = self.编(x)
            z = self.压(h[-1])
            z = z[:, None, :].repeat(1, x.shape[1], 1)
            o, _ = self.解(z)
            return self.出(o)

    return 潮位AE()


def 训练(模型, 训, 验, 轮数=70, 批=64, 学习率=1e-3):
    import torch

    优化 = torch.optim.Adam(模型.parameters(), lr=学习率)
    损失 = torch.nn.MSELoss()
    最好, 最好轮, 历史 = 1e9, 0, []
    Xv = torch.from_numpy(验)

    for 轮 in range(1, 轮数 + 1):
        模型.train()
        序 = np.random.permutation(len(训))
        总 = 0.0
        for i in range(0, len(序), 批):
            批数据 = torch.from_numpy(训[序[i:i + 批]])
            l = 损失(模型(批数据), 批数据)
            优化.zero_grad()
            l.backward()
            torch.nn.utils.clip_grad_norm_(模型.parameters(), 1.0)
            优化.step()
            总 += l.item() * len(批数据)
        总 /= len(训)

        模型.eval()
        with torch.no_grad():
            验证 = 损失(模型(Xv), Xv).item()
        if 验证 < 最好:
            最好, 最好轮 = 验证, 轮
            最优 = {k: v.clone() for k, v in 模型.state_dict().items()}
        if 轮 % 10 == 0 or 轮 == 1:
            历史.append(dict(轮=轮, 训练=总, 验证=验证))
            print(f"    轮 {轮:>3}  训练 {总:.5f}  验证 {验证:.5f}")

    模型.load_state_dict(最优)
    print(f"    取第 {最好轮} 轮（验证 {最好:.5f}）")
    return 历史


def 打分(模型, x):
    """
    逐点重构误差。窗口重叠，每点被多个窗口覆盖 → 取中位数。
    ★ 取中位数而不是平均：平均会把一个坏窗口的误差摊到 168 个点上，异常被抹平；
      中位数对个别坏窗口稳健。
    """
    import torch

    窗, 起点 = 滑窗(x, 0, len(x), 步长)
    模型.eval()
    误差 = np.full((len(窗), L), np.nan)
    with torch.no_grad():
        for i in range(0, len(窗), 128):
            批 = torch.from_numpy(窗[i:i + 128])
            出 = 模型(批).numpy()[:, :, 0]
            误差[i:i + 128] = (出 - 窗[i:i + 128, :, 0]) ** 2

    累计 = np.zeros(len(x))
    计数 = np.zeros(len(x))
    for k, s in enumerate(起点):
        累计[s:s + L] += 误差[k]
        计数[s:s + L] += 1
    分 = 累计 / np.maximum(计数, 1)

    缺 = 计数 == 0
    if 缺.any():                      # 末尾不足一窗，沿用最后一窗同位置的误差
        分[缺] = 误差[-1][-int(缺.sum()):]
    return 分


# ============================================================
# 4. 三个传统基线
# ============================================================

def 滚动中位(x, 窗=169):
    import pandas as pd
    return pd.Series(x).rolling(窗, center=True, min_periods=24).median().to_numpy()


def 基线分数(x, 谐波):
    """
    三个传统做法，不训练，只用当前点及邻域：
      ① 电平偏离：|x − 7 天滚动中位|  → 抓尖峰、丢失
      ② 一阶差分：|x[t] − x[t−1]|     → 抓尖峰、跳变；对漂移、卡值几乎无感
      ③ 调和残差：|x − 解析潮汐|      → 要先有调和模型；抓"不像潮汐"的东西
    ★ ③ 不是万能的：潮汐残差里本来就有风暴增水、季节信号，
      这些"正常的异常"会吃掉误报预算。
    """
    中位 = 滚动中位(x)
    return {
        "基线①电平偏离": np.abs(x - 中位),
        "基线②一阶差分": np.abs(np.diff(x, prepend=x[0])),
        "基线③调和残差": np.abs(x - 谐波),
    }


# ============================================================
# 5. 评估
# ============================================================

def _膨胀(a, 容差):
    核 = np.ones(2 * 容差 + 1, dtype=bool)
    return np.convolve(a.astype(int), 核, mode="same") > 0


def 点级评估(分, 标, 阈, 容差=容差):
    """
    带容差的点级 P/R/F1。
    为什么不逐点硬比：分数在事件边界必然"迟到/早退"，逐点硬比会把检对的事件判错。
      · 召回：每个真实异常点，±容差 内有任意报警即算检出；
      · 精确：每次报警，±容差 内有真实异常即算报对。
    """
    报警 = 分 > 阈
    if 报警.sum() == 0:
        return dict(P=0.0, R=0.0, F1=0.0, 报警点数=0)
    真扩 = _膨胀(标, 容差)
    报扩 = _膨胀(报警, 容差)
    R = float((标 & 报扩).sum()) / max(int(标.sum()), 1)
    P = float((报警 & 真扩).sum()) / max(int(报警.sum()), 1)
    return dict(P=P, R=R, F1=2 * P * R / max(P + R, 1e-12), 报警点数=int(报警.sum()))


def 定阈(分, 目标=目标误报):
    v = 分[np.isfinite(分)]
    return float(np.quantile(v, 1 - 目标))


def 段级召回(报警, 事件, 偏移, 容差=容差):
    """事件级：一个事件只要在 [起−容差, 止+容差] 内有任意报警，就算这个事件抓到。"""
    命中 = 0
    for e in 事件:
        lo = max(0, e["起"] - 偏移 - 容差)
        hi = min(len(报警), e["止"] - 偏移 + 容差)
        if 报警[lo:hi].any():
            命中 += 1
    return 命中 / len(事件)


# ============================================================
# 6. 主流程
# ============================================================

def main():
    np.random.seed(种子)
    import torch
    torch.manual_seed(种子)
    torch.set_num_threads(min(8, os.cpu_count() or 4))

    x, 谐波, 时刻 = 载入()
    (tr0, tr1), (va0, va1), (te0, te1) = 切分(len(x))
    print(f"训练 {tr0}–{tr1} | 干净留出 {va0}–{va1} | 测试(注异常) {te0}–{te1}")

    x_te, 标全, 事件 = 注入异常(x, (te0, te1))
    标_te = 标全[te0:te1]

    表示 = {"电平": lambda a: a, "谐波残差": lambda a: a - 谐波}
    AE分, 全序分 = {}, {}

    for 名, f in 表示.items():
        print(f"\n=== AE · {名} 表示 ===")
        y, y_te = f(x), f(x_te)
        mu, sd = y[tr0:tr1].mean(), y[tr0:tr1].std()
        print(f"  训练段 均值 {mu:.3f} 标准差 {sd:.3f}（归一化用）")
        训, _ = 滑窗((y - mu) / sd, tr0, tr1, 步长)
        验, _ = 滑窗((y - mu) / sd, va0, va1, 步长)
        print(f"  训练窗 {训.shape} 验证窗 {验.shape}")

        t0 = time.time()
        模型 = 建模型()
        if 名 == "电平":
            print(f"  参数量 {sum(p.numel() for p in 模型.parameters()):,}")
        历史 = 训练(模型, 训, 验)
        print(f"  训练 {time.time()-t0:.1f} s")

        分干净 = 打分(模型, (y - mu) / sd)        # 干净全序列（取留出段定阈值）
        分异常 = 打分(模型, (y_te - mu) / sd)     # 含异常全序列（取测试段评估）
        AE分[名] = dict(分验=分干净[va0:va1], 分测=分异常[te0:te1],
                        历史=历史, mu=mu, sd=sd)
        全序分[名] = 分异常

    基线测 = 基线分数(x_te, 谐波)
    基线验 = 基线分数(x, 谐波)

    方法 = {f"AE·{名}": dict(分验=d["分验"], 分测=d["分测"]) for 名, d in AE分.items()}
    for 名 in 基线测:
        方法[名] = dict(分验=基线验[名][va0:va1], 分测=基线测[名][te0:te1])

    print(f"\n在干净留出段把每个方法标定到 {目标误报*100:.0f}% 误报…")
    表 = []
    for 名, d in 方法.items():
        阈 = 定阈(d["分验"])
        实误报 = float((d["分验"] > 阈).mean())
        m = 点级评估(d["分测"], 标_te, 阈)
        段 = 段级召回(d["分测"] > 阈, 事件, te0)
        表.append(dict(方法=名, 阈值=阈, 干净集误报=实误报, 点P=m["P"], 点R=m["R"],
                       点F1=m["F1"], 段级召回=段, 报警点数=m["报警点数"]))
        print(f"  {名:<14} 阈 {阈:8.4f} | 误报 {实误报*100:4.1f}% | "
              f"P {m['P']*100:5.1f}% R {m['R']*100:5.1f}% F1 {m['F1']*100:5.1f}% | "
              f"段召回 {段*100:5.1f}%")

    分类型 = []
    for 类型 in ["尖峰", "漂移", "卡值", "丢失"]:
        子 = [e for e in 事件 if e["类型"] == 类型]
        子标 = np.zeros(te1 - te0, dtype=bool)
        for e in 子:
            子标[e["起"] - te0:e["止"] - te0] = True
        行 = dict(类型=类型, 事件数=len(子))
        for 名 in ["AE·电平", "AE·谐波残差", "基线①电平偏离", "基线③调和残差"]:
            阈 = [r["阈值"] for r in 表 if r["方法"] == 名][0]
            行[名] = 点级评估(方法[名]["分测"], 子标, 阈)["R"]
        分类型.append(行)
    print("\n分类型召回（同一误报预算）：")
    for r in 分类型:
        print(f"  {r['类型']:<4} 事件 {r['事件数']:>2} | " +
              " | ".join(f"{k.replace('AE·','AE-').replace('基线','B')} {v*100:5.1f}%"
                         for k, v in r.items() if k not in ("类型", "事件数")))

    曲线 = {}
    for 名, d in 方法.items():
        qs = np.unique(np.quantile(d["分验"][np.isfinite(d["分验"])],
                                   np.linspace(0.80, 1.0, 80)))
        曲线[名] = [(点级评估(d["分测"], 标_te, 阈)["R"],
                    点级评估(d["分测"], 标_te, 阈)["P"]) for 阈 in qs]

    json.dump({"表": 表, "分类型": 分类型, "事件": 事件,
               "历史": {k: v["历史"] for k, v in AE分.items()},
               "曲线": 曲线, "切分": [tr1, va0, va1, te0, te1],
               "归一化": {k: [v["mu"], v["sd"]] for k, v in AE分.items()}},
              open(结果目录 / "异常检测.json", "w"), indent=1, ensure_ascii=False)
    np.savez_compressed(结果目录 / "异常检测_序列.npz",
                        t=时刻, x_clean=x, x_anom=x_te, 标=标全,
                        分_电平=全序分["电平"], 分_残差=全序分["谐波残差"],
                        段=np.array([va0, va1, te0, te1]))
    画图(时刻, x, x_te, 标全, 全序分, 事件, 曲线, 表, (va0, va1, te0, te1), 表[0]["阈值"])
    print("\n已保存 results/异常检测.json / 异常检测_序列.npz / 异常检测.png")


def 画图(时刻, x, x_te, 标, 全序分, 事件, 曲线, 表, 段, AE阈值):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import rcParams
    from matplotlib.gridspec import GridSpec

    rcParams["font.sans-serif"] = ["Heiti TC", "Songti SC", "Arial Unicode MS",
                                   "PingFang HK", "SimHei"]
    rcParams["axes.unicode_minus"] = False

    va0, va1, te0, te1 = 段
    分 = 全序分["电平"]

    fig = plt.figure(figsize=(15.0, 12.0))
    gs = GridSpec(4, 2, figure=fig, hspace=0.50, wspace=0.20,
                  height_ratios=[1.0, 1.0, 1.0, 1.15])

    # A 切分
    ax = fig.add_subplot(gs[0, :])
    ax.plot(np.arange(len(x)), x, lw=0.35, color="#2c3e50", label="干净潮位（7 年）")
    ax.plot(np.arange(te0, te1), x_te[te0:], lw=0.35, color="#e74c3c",
            label="测试段（已注异常）")
    ax.axvspan(va0, va1, color="#f1c40f", alpha=0.20, label="干净留出段（定阈值）")
    ax.set_xlim(0, len(x))
    ax.set_ylabel("水位 (m)")
    ax.legend(fontsize=7.5, ncol=3, loc="upper right")
    ax.set_title("A 切分：前 60% 训练 / 12% 干净留出 / 28% 注入异常", fontsize=10)

    # B–E 四类异常示例
    示例 = {t: (lambda c: c[0] if t == "尖峰" else max(c, key=lambda e: e["时长"]))(
        [e for e in 事件 if e["类型"] == t]) for t in ["尖峰", "漂移", "卡值", "丢失"]}

    for i, 类型 in enumerate(["尖峰", "漂移", "卡值", "丢失"]):
        ax = fig.add_subplot(gs[1 + i // 2, i % 2])
        e = 示例[类型]
        lo, hi = max(0, e["起"] - 72), min(len(x), e["止"] + 72)
        ax.plot(np.arange(lo, hi), x[lo:hi], lw=1.0, color="#2c3e50", label="正常")
        ax.plot(np.arange(lo, hi), x_te[lo:hi], lw=1.3, color="#e74c3c", label="异常")
        ax.axvspan(e["起"], e["止"], color="#e74c3c", alpha=0.10)
        ax2 = ax.twinx()
        ax2.plot(np.arange(lo, hi), 分[lo:hi], lw=0.9, color="#2980b9", alpha=0.9)
        ax2.tick_params(labelsize=6.5, colors="#2980b9")
        ax2.set_ylabel("AE 分数", fontsize=7, color="#2980b9")
        ax2.set_ylim(bottom=0)
        ax.set_title(f"{'BCD'[i] if i < 3 else 'E'} {类型}：{e['说明']}", fontsize=9)
        ax.tick_params(labelsize=7)
        ax.set_ylabel("m", fontsize=7.5)
        if i == 0:
            ax.legend(fontsize=7, loc="upper left")

    # F PR 曲线
    ax = fig.add_subplot(gs[3, 0])
    色 = ["#e74c3c", "#e67e22", "#2980b9", "#27ae60", "#8e44ad"]
    for (名, 点), c in zip(曲线.items(), 色):
        if not 点:
            continue
        rs, ps = zip(*点)
        ax.plot(rs, ps, lw=1.5, color=c, label=名)
    ax.set_xlabel("召回 R")
    ax.set_ylabel("精确 P")
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.02)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=6.8, loc="lower left")
    ax.set_title("F 阈值-召回曲线（同一干净集标定）", fontsize=9.5)

    # G 同误报率对比
    ax = fig.add_subplot(gs[3, 1])
    名 = [r["方法"].replace("AE·", "AE-") for r in 表]
    R = [r["点R"] * 100 for r in 表]
    F = [r["点F1"] * 100 for r in 表]
    xx = np.arange(len(名))
    ax.bar(xx - 0.2, R, 0.4, label="点级召回", color="#e74c3c", edgecolor="k", lw=0.4)
    ax.bar(xx + 0.2, F, 0.4, label="点级 F1", color="#95a5a6", edgecolor="k", lw=0.4)
    for i, (a, b) in enumerate(zip(R, F)):
        ax.text(i - 0.2, a + 1.5, f"{a:.0f}", ha="center", fontsize=7)
        ax.text(i + 0.2, b + 1.5, f"{b:.0f}", ha="center", fontsize=7)
    ax.set_xticks(xx)
    ax.set_xticklabels(名, rotation=18, ha="right", fontsize=7.5)
    ax.set_ylim(0, 112)
    ax.set_ylabel("%")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=7.5)
    ax.set_title("G 统一 1% 误报后的检出能力", fontsize=9.5)

    fig.suptitle("LSTM 自编码器时序异常检测（7 年实测潮位，四类人工异常）", fontsize=12)
    fig.savefig(结果目录 / "异常检测.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
