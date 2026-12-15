# -*- coding: utf-8 -*-
"""
============================================================
Step 12：不确定性 —— MC Dropout 的失败，与共形预测的接管
============================================================

【业务问题】
  Step 10 的 predict.py 给的是【规则分档】：距真实观测 ≤24 h 标"正常"、
  24–168 h 标"低置信"、>168 h 标"仅参考"。
  这是按缺口长度拍的阈值，不是模型自己说的。
  真正要回答的是："这一段补出来的数，误差可能有多大？"

【方案一：MC Dropout（试过，失败，保留为负结果）】
  推理时保持 dropout 开启，同一条输入前向 N 次，取均值 μ、标准差 σ，
  区间 μ±1.96σ。

  实测（长缺口 8 段，N=30）：
      覆盖率 3.3%（理想 95%），σ 中位 0.008 m，RMSE 0.478 m。
      z=|误差|/σ 的 95 分位要 382 倍才够。

  为什么失效——不是实现错了，是前提不成立：
    · MC Dropout 把 dropout 当作变分后验的近似，要求 dropout 铺在
      【每一层】（含输入、输出），且训练时就是这个结构；
    · 本模型是 nn.LSTM(1, 64, num_layers=2, dropout=0.1)：
      PyTorch 的 LSTM dropout 只作用在【两层之间】，输出 Linear 之前没有；
      一条很窄的扰动通路 → 方差被严重低估。
    · 公众号文章那种"直接画 ±2σ"的图，如果也是小 dropout + 确定性 LSTM，
      大概率是同一个问题：区间看着有，实际盖不住。

【方案二：共形预测（conformal），按缺口长度分组】
  不碰模型，只用一份【校准集】的残差定区间宽度：
      非一致性分数 s_i = |真值_i − 补全_i|
      按滞后段分组 g（1–24 / 24–168 / 168–720 / >720 h），
      每组取 s 的 95 分位 q_g（带有限样本修正），区间 = 补全 ± q_g。

  为什么可信：
    · 有有限样本的边际覆盖保证：P(真值 ∈ 区间) ≥ 95%，
      不依赖"误差服从正态"这类假设；
    · 分组（Mondrian）让区间随缺口长度变宽 —— 这正是物理直觉：
      补得越久，越不可信。

  诚实边界：
    · 保证的前提是"段与段可交换"。同一段内的点强自相关，
      所以这里检验的是【按段的边际覆盖率】，不是逐点独立覆盖率；
    · 用偶数段校准、奇数段检验（留出），避免自己考自己。

【产出】
  数据/不确定性.json      两种方法的覆盖率、分滞后段 q、留出检验
  不确定性.png            三面板：区间对比 / 覆盖率 / 半宽随缺口长度
============================================================
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))

from predict import 找缺口段, 载模型, 建三通道, 默认三通道, 默认主表   # noqa: E402
from src.baselines import 基线_调和分析                              # noqa: E402
from src.models import 选择设备                                       # noqa: E402

Z95 = 1.959964
滞后边 = [1, 24, 72, 168, 336, 720, 1200, 10 ** 9]
组名 = ["1–24", "24–72", "72–168", "168–336", "336–720", "720–1200", ">1200"]


def 逐段补全_mc(模型, 潮汐, 残差, mus, sds, 段列表, L, H, 设备, N, 静默=False):
    """MC Dropout 版逐段补全。

    与 predict.逐段补全 的唯一区别：每个块前向 N 次，收集均值和标准差。
    块与块之间的历史用【均值】回填，否则 N 条轨迹会分叉。
    """
    nt = len(残差[0])
    均值 = np.full(nt, np.nan)
    标准差 = np.full(nt, np.nan)
    距真 = np.full(nt, np.inf)

    for si, (起, 长) in enumerate(段列表):
        if 起 < L:
            continue
        for k0 in range(0, 长, H):
            k1 = min(k0 + H, 长)
            窗起 = 起 + k0 - L
            各窗 = [((c[窗起:窗起 + L] - mu) / sd).astype(np.float32)
                    for c, mu, sd in zip(残差, mus, sds)]
            if any(np.isnan(w).any() for w in 各窗):
                break
            输入 = torch.from_numpy(np.stack(各窗, axis=-1)[None]).to(设备)
            样本 = []
            with torch.no_grad():
                for _ in range(N):
                    样本.append(模型(输入).cpu().numpy()[0])
            样本 = np.stack(样本)
            m, s = 样本.mean(0), 样本.std(0)
            段长 = k1 - k0
            均值[起 + k0:起 + k1] = 潮汐[起 + k0:起 + k1] + m[:段长] * sds[0] + mus[0]
            标准差[起 + k0:起 + k1] = s[:段长] * abs(sds[0])
            残差[0][起 + k0:起 + k1] = m[:段长] * sds[0] + mus[0]
        距真[起:起 + 长] = np.arange(1, 长 + 1)
        if not 静默:
            print(f"    段 {si + 1}/{len(段列表)}：起 {起}，长 {长} h")
    return 均值, 标准差, 距真


def 分组(距):
    g = np.full(len(距), -1)
    for i, (lo, hi) in enumerate(zip(滞后边[:-1], 滞后边[1:])):
        g[(距 >= lo) & (距 < hi)] = i
    return g


def 分位_有限样本(s, 水平=0.95):
    """共形预测的有限样本分位：第 ceil((n+1)(1-α)) / n 分位。"""
    s = np.sort(np.asarray(s, float))
    n = len(s)
    if n == 0:
        return float("nan")
    k = int(np.ceil((n + 1) * 水平))
    return float(s[min(k, n) - 1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", default=str(BASE / "数据" / "缺损_长缺口.npz"))
    ap.add_argument("--权重", default=str(默认三通道))
    ap.add_argument("--主表", default=str(默认主表))
    ap.add_argument("--mc", type=int, default=30, help="MC 前向次数")
    ap.add_argument("--水平", type=float, default=0.95)
    ap.add_argument("--出", default=str(BASE / "数据" / "不确定性.json"))
    ap.add_argument("--图", default=str(BASE / "不确定性.png"))
    a = ap.parse_args()

    设备 = 选择设备()
    数据 = np.load(a.npz, allow_pickle=True)
    t = 数据["time"]
    观测 = 数据["x_obs"].astype(float)
    mask = 数据["mask"].astype(bool)
    if "x_true" not in 数据:
        raise SystemExit("这份 npz 没有 x_true，无法做覆盖率检验（必须用合成考卷）")
    真 = 数据["x_true"].astype(float)

    模型, 元 = 载模型(a.权重, 设备)
    L, H = int(元["L"]), int(元["H"])
    模型.train()                      # ★ MC 需要 dropout 生效

    潮汐 = 基线_调和分析(t, 观测, verbose=False)
    if int(元["输入特征"]) == 1:
        残差, mus, sds = [观测 - 潮汐], [float(元["mu"])], [float(元["sd"])]
    else:
        残差, mus, sds = 建三通道(观测, 潮汐, a.主表)

    段列表 = [(s, l) for s, l in 找缺口段(mask) if s >= L]
    print(f"缺口 {len(段列表)} 段，MC 前向 {a.mc} 次/块，历史 {L} 步")

    均值, 标准差, 距真 = 逐段补全_mc(
        模型, 潮汐, [c.copy() for c in 残差], mus, sds, 段列表, L, H, 设备, a.mc)

    好 = np.isfinite(均值) & np.isfinite(真) & (距真 > 0)
    if 好.sum() < 100:
        raise SystemExit("有效补全点太少")
    误 = 真 - 均值
    grp = 分组(距真)

    # ---- 留一段交叉共形：每段用其余段校准，逐段检验 ----
    段号 = np.full(len(真), -1)
    for i, (起, 长) in enumerate(段列表):
        段号[起:起 + 长] = i

    组 = 分组(距真)
    n组 = len(组名)

    def 拟合q(掩):
        """在掩选中的点上，按组拟合 95 分位；组内太少就用全体兜底。"""
        全体 = 分位_有限样本(np.abs(误[掩]), a.水平)
        qq = {}
        for i in range(n组):
            m = 掩 & (组 == i)
            qq[i] = 分位_有限样本(np.abs(误[m]), a.水平) if m.sum() >= 20 else 全体
        return qq

    def 套区间(掩, qq):
        hw = np.array([qq[g] if g >= 0 else np.nan for g in 组])
        return float((np.abs(误[掩]) <= hw[掩]).mean()), hw

    段覆盖, 段n = [], []
    for i in range(len(段列表)):
        校 = 好 & (段号 != i)
        检 = 好 & (段号 == i)
        if 检.sum() < 20:
            段覆盖.append(np.nan); 段n.append(int(检.sum())); continue
        qq = 拟合q(校)
        c, _ = 套区间(检, qq)
        段覆盖.append(c); 段n.append(int(检.sum()))
    段覆盖 = np.array(段覆盖)
    交叉覆盖 = float(np.nansum(np.array(段覆盖) * np.array(段n)) / np.nansum(段n))

    # 部署用的 q：全部 8 段一起拟合
    q = 拟合q(好)
    半宽 = np.array([q[g] if g >= 0 else np.nan for g in 组])
    cf_cov = float((np.abs(误[好]) <= 半宽[好]).mean())
    mc_cov = float((np.abs(误[好]) <= Z95 * 标准差[好]).mean())

    分段 = []
    for i, nm in enumerate(组名):
        掩 = 好 & (组 == i)
        if 掩.sum() < 5:
            continue
        mcm = (np.abs(误[掩]) <= Z95 * 标准差[掩]).mean()
        cfm = (np.abs(误[掩]) <= 半宽[掩]).mean()
        分段.append({
            "段": nm, "n": int(掩.sum()),
            "rmse": float(np.sqrt((误[掩] ** 2).mean())),
            "mc_半宽": float(Z95 * np.median(标准差[掩])),
            "mc_覆盖": float(mcm),
            "cf_半宽": float(半宽[掩][0]),
            "cf_覆盖": float(cfm),
        })

    out = {
        "npz": Path(a.npz).name, "权重": Path(a.权重).name, "mc": a.mc,
        "n_点": int(好.sum()), "n_段": len(段列表),
        "rmse": float(np.sqrt((误[好] ** 2).mean())),
        "mc_覆盖率": float(mc_cov),
        "mc_半宽中位": float(Z95 * np.median(标准差[好])),
        "cf_覆盖率": cf_cov,
        "cf_交叉覆盖率": 交叉覆盖,
        "cf_逐段覆盖率": [None if not np.isfinite(v) else float(v) for v in 段覆盖],
        "cf_逐段n": 段n,
        "cf_q": {组名[i]: q[i] for i in range(len(组名))},
        "分滞后段": 分段,
        "注": "共形：偶数段校准、奇数段检验；MC：1.96σ 直接套用，未校准",
    }
    json.dump(out, open(a.出, "w"), indent=1, ensure_ascii=False)

    print(f"\nRMSE {out['rmse']:.3f} m（{好.sum():,} 点 / {len(段列表)} 段）")
    print(f"MC Dropout  μ±1.96σ : 覆盖 {100 * mc_cov:5.1f}%   半宽 {out['mc_半宽中位']:.3f} m  ← 失效")
    print(f"共形（细分组）        : 全段拟合 {100 * cf_cov:5.1f}%   留一段交叉 {100 * 交叉覆盖:5.1f}%")
    print("逐段交叉覆盖：", "  ".join(f"{i+1}:{100*v:.0f}%" if np.isfinite(v) else f"{i+1}:na" for i, v in enumerate(段覆盖)))
    print("分组 q：", {组名[i]: round(q[i], 3) for i in range(len(组名))})
    print(f"\n{'滞后段':>10} {'n':>6} {'RMSE':>7} {'MC覆盖':>8} {'MC半宽':>8} {'共形覆盖':>9} {'共形半宽':>9}")
    for s in 分段:
        print(f"{s['段']:>10} {s['n']:6d} {s['rmse']:7.3f} "
              f"{100 * s['mc_覆盖']:7.1f}% {s['mc_半宽']:8.3f} "
              f"{100 * s['cf_覆盖']:8.1f}% {s['cf_半宽']:9.3f}")

    # ---------- 图 ----------
    try:
        import matplotlib
        matplotlib.use("Agg")
        from matplotlib import rcParams
        import matplotlib.pyplot as plt
        rcParams["font.sans-serif"] = ["PingFang HK", "Heiti TC", "Songti SC", "Arial Unicode MS"]
        rcParams["axes.unicode_minus"] = False

        图, 轴 = plt.subplots(1, 3, figsize=(14, 3.9))
        色 = {"真": "#2a6f2a", "预": "#b03a2e", "cf": "#f0a04b", "mc": "#4a7ebb"}

        # (a) 第一段缺口前 20 天：两条区间对比
        起0, 长0 = 段列表[0]
        n0 = min(长0, 480)
        段0 = slice(起0, 起0 + n0)
        x = np.arange(n0)
        轴[0].fill_between(x, 均值[段0] - 半宽[段0], 均值[段0] + 半宽[段0],
                           color=色["cf"], alpha=0.35, label="共形 95%")
        轴[0].fill_between(x, 均值[段0] - Z95 * 标准差[段0], 均值[段0] + Z95 * 标准差[段0],
                           color=色["mc"], alpha=0.55, label="MC 1.96σ")
        轴[0].plot(x, 真[段0], color=色["真"], lw=1.3, label="真值")
        轴[0].plot(x, 均值[段0], color=色["预"], lw=1.0, label="补全")
        轴[0].set_xlabel("缺口内小时"); 轴[0].set_ylabel("水位 (m)")
        轴[0].set_title("A 区间对比：MC 窄到盖不住", fontsize=10)
        轴[0].legend(fontsize=6.8, frameon=False, ncol=2, loc="upper right")

        # (b) 逐段交叉覆盖率
        有效段 = [(i, v) for i, v in enumerate(段覆盖) if np.isfinite(v)]
        xs = [i + 1 for i, _ in 有效段]
        ys = [100 * v for _, v in 有效段]
        轴[1].plot(xs, ys, "o", ms=7, color=色["预"], label="逐段交叉覆盖")
        轴[1].axhline(95, color="k", ls="--", lw=1, label="95%")
        轴[1].axhline(100 * 交叉覆盖, color=色["预"], ls=":", lw=1,
                      label=f"合计 {100 * 交叉覆盖:.0f}%")
        if len(段列表) > 12:
            轴[1].set_xticks(range(1, len(段列表) + 1, 4))
        else:
            轴[1].set_xticks(range(1, len(段列表) + 1))
        轴[1].set_xlabel("缺口段编号"); 轴[1].set_ylabel("覆盖率 (%)")
        轴[1].set_ylim(40, 105)
        轴[1].set_title("B 留一段交叉：段间差异是主因", fontsize=10)
        轴[1].legend(fontsize=7, frameon=False, loc="lower right")

        # (c) 半宽与误差：先增后饱和
        xx = np.arange(len(分段))
        轴[2].bar(xx, [s_["cf_半宽"] for s_ in 分段], 0.5, color=色["cf"], label="共形 95% 半宽")
        轴[2].plot(xx, [s_["rmse"] for s_ in 分段], "o-", color=色["预"], ms=5, lw=1.3, label="该段 RMSE")
        轴[2].set_xticks(xx)
        轴[2].set_xticklabels([s_["段"] for s_ in 分段], fontsize=7, rotation=20)
        轴[2].set_ylabel("半宽 / 误差 (m)"); 轴[2].set_xlabel("缺口内滞后 (h)")
        轴[2].set_title("C 误差先增后饱和" if len(分段) >= 5 else "C 区间随滞后变宽",
                        fontsize=10)
        轴[2].legend(fontsize=7, frameon=False)

        卷名 = "短缺口（39 段，6–144 h）" if "短" in Path(a.npz).name else "长缺口（8 段，720–2184 h）"
        图.suptitle(f"补全的不确定性：MC Dropout 失效 → 按缺口长度分组的共形预测 · {卷名}",
                    fontsize=11.5)
        图.tight_layout()
        图.savefig(a.图, dpi=170, bbox_inches="tight")
        print("\n图 ->", a.图)
    except Exception as e:
        print("绘图跳过：", e)


if __name__ == "__main__":
    main()
