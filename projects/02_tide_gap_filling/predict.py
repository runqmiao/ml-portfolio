# -*- coding: utf-8 -*-
"""
============================================================
predict.py —— 一个命令，把洞补出来（Step 10 打包）
============================================================

用法
----
    python predict.py --npz 数据/缺损_长缺口.npz --出 结果.csv
    python predict.py --npz 数据/缺损_长缺口.npz --出 结果.csv --权重 数据/整块权重_①单通道.pt

输入 npz 至少要有 `time`、`x_obs`（缺测处为 NaN）、`mask`（True = 该步有真实观测，
与本项目其它脚本同一口径）。
若含 `x_true`，脚本会顺带报一份对照指标（仅在合成考卷上有真值）。

输出 CSV 三列：时间、补全值、置信标记

    正常     距上一个真实观测 < 24 h      —— 模型在这里的短缺口误差 < 0.21 m
    低置信   24–168 h                    —— 长缺口区，参考 RMSE 0.48 m
    仅参考   > 168 h                     —— 已进入纯调和外推主导区
    无法补全 缺口前面没有 336 步（14 天）真实历史，不硬编

为什么置信度按“距真实观测多远”分，而不是按“缺口多长”分：
    模型是整块输出（一次前向吐 2184 步），同一段缺口里前几天的可靠性
    明显高于第 90 天。按缺口长度一刀切会把整段都标成同一档，掩盖这个差别。

物理保底（写进 MODEL_CARD 的那条）：
    整块模型最坏情况是“残差一律输出 0”，此时补全 = 纯调和潮汐，
    长缺口 RMSE 也就 0.532 m。所以这些数不会比物理基线更离谱。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))

from src.baselines import 基线_调和分析          # noqa: E402
from src.metrics import 评估                    # noqa: E402
from src.models import 模型配置, 潮位LSTM, 选择设备  # noqa: E402

默认权重 = BASE / "数据" / "整块权重_①单通道.pt"
默认三通道 = BASE / "数据" / "整块权重_②三通道.pt"
默认主表 = BASE / "数据" / "水位_主表.npz"

# 分档阈值（步 = 1 小时）
档1 = 24
档2 = 168

# 共形区间：滞后分组边界与 step12 保持一致
滞后边 = [1, 24, 72, 168, 336, 720, 1200, 10 ** 9]
组名 = ["1–24", "24–72", "72–168", "168–336", "336–720", "720–1200", ">1200"]
区间表 = BASE / "数据" / "不确定性.json"


def 找缺口段(mask):
    """连续缺测段 → [(起点, 长度), ...]"""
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


def 置信标记(距真观测):
    """按“距最近的真实观测多少步”分档。"""
    标记 = np.full(len(距真观测), "仅参考", dtype=object)
    标记[距真观测 <= 档2] = "低置信"
    标记[距真观测 <= 档1] = "正常"
    return 标记


def 载模型(路径, 设备):
    权重 = torch.load(路径, map_location="cpu", weights_only=False)
    配置 = 模型配置(**{k: v for k, v in 权重["配置"].items()})
    模型 = 潮位LSTM(配置).to(设备)
    模型.load_state_dict(权重["state_dict"])
    模型.eval()
    元 = {k: 权重.get(k) for k in ("mu", "sd", "L", "H")}
    元["输入特征"] = 配置.输入特征
    return 模型, 元


def 建三通道(观测, 潮汐, 主表路径):
    """复刻 step9 的三通道定义：本站残差 + 两个邻站残差。

    邻站只用它们的**实测**序列做调和分析，不含本站信息，所以不构成泄漏。
    注意：三通道权重的 mu/sd 没有存进 .pt（step9 是现场算的），
    必须按同一口径在训练段（2003–2006）上重算，否则输入尺度会错。
    """
    if not Path(主表路径).exists():
        raise SystemExit(f"三通道需要 {主表路径}（含 van1 / Astoria 邻站），找不到")
    主 = np.load(主表路径, allow_pickle=True)
    t = 主["time"]
    if len(t) != len(观测):
        raise SystemExit("输入序列与 水位_主表.npz 长度不一致，不能套三通道")
    残差 = [观测 - 潮汐]
    for 站 in ("van1", "Astoria"):
        残差.append(主[站] - 基线_调和分析(t, 主[站], verbose=False))
    b1 = int(np.searchsorted(t, np.datetime64("2007-01-01")))
    mus = [float(np.nanmean(c[:b1])) for c in 残差]
    sds = [float(np.nanstd(c[:b1])) for c in 残差]
    return 残差, mus, sds


def 逐段补全(模型, 潮汐, 残差, mus, sds, 段列表, L, H, 设备):
    """
    对每个缺口段，按 H 步一块向前推；块与块之间用“已经补出来的值”当历史。

    段内第一块：历史全是真实观测。
    段内第二块起：历史里含补出来的数 —— 这也是为什么 >168 h 只标“仅参考”。
    """
    全 = np.full(len(残差[0]), np.nan, dtype=float)
    距真 = np.full(len(残差[0]), np.inf, dtype=float)
    缺口标记 = {}
    C = len(残差)

    for 起, 长 in 段列表:
        if 起 < L:
            缺口标记[起] = "无法补全"
            continue
        for k0 in range(0, 长, H):
            k1 = min(k0 + H, 长)
            窗起 = 起 + k0 - L
            # 训练时输入是标准化后的残差 ((r - mu) / sd)，这里必须同口径
            各窗 = [((c[窗起:窗起 + L] - mu) / sd).astype(np.float32)
                    for c, mu, sd in zip(残差, mus, sds)]
            if any(np.isnan(w).any() for w in 各窗):
                # 历史里仍有缺测（只可能出现在前一块没补齐的情况），退化为潮汐外推
                缺口标记[起] = "无法补全"
                break
            输入 = np.stack(各窗, axis=-1)[None]
            with torch.no_grad():
                预残 = 模型(torch.from_numpy(输入.copy()).to(设备)).cpu().numpy()[0]
            预残 = 预残 * sds[0] + mus[0]
            段长 = k1 - k0
            全[起 + k0:起 + k1] = 潮汐[起 + k0:起 + k1] + 预残[:段长]
            # 这一块之后，历史里就混进补出来的数了
            残差[0][起 + k0:起 + k1] = 预残[:段长]
        距真[起:起 + 长] = np.arange(1, 长 + 1)
        缺口标记.setdefault(起, "已补全")
    return 全, 距真, 缺口标记


def 按滞后取q(距):
    """把每个点的滞后步数映射到那一组的共形半宽。"""
    if not 区间表.exists():
        return None
    q = json.load(open(区间表, encoding="utf-8")).get("cf_q", {})
    if not q:
        return None
    hw = np.full(len(距), np.nan)
    for i, (lo, hi) in enumerate(zip(滞后边[:-1], 滞后边[1:])):
        m = (距 >= lo) & (距 < hi)
        hw[m] = q.get(组名[i], np.nan)
    return hw


def main():
    ap = argparse.ArgumentParser(description="LSTM 潮位缺口补全：一命令出结果")
    ap.add_argument("--npz", required=True, help="含 time / x_obs / mask 的 npz")
    ap.add_argument("--出", dest="出", default="结果.csv", help="输出 CSV 路径")
    ap.add_argument("--权重", default=None,
                    help="整块模型权重 .pt（默认按 --三通道 自动选）")
    ap.add_argument("--三通道", action="store_true",
                    help="用 本站+van1+Astoria 三通道权重（仅适用于 Lview 序列，"
                         "长缺口 RMSE 0.477 的那版）")
    ap.add_argument("--主表", default=str(默认主表), help="水位_主表.npz 路径（三通道用）")
    ap.add_argument("--区间", action="store_true",
                    help="加两列 95%% 区间（下界/上界），宽度来自 数据/不确定性.json 的共形标定表")
    ap.add_argument("--静默", action="store_true", help="不打印过程")
    a = ap.parse_args()

    设备 = 选择设备()
    数据 = np.load(a.npz, allow_pickle=True)
    for 键 in ("time", "x_obs", "mask"):
        if 键 not in 数据:
            raise SystemExit(f"{a.npz} 里没有 `{键}`，predict.py 需要 time / x_obs / mask")
    t = 数据["time"]
    观测 = 数据["x_obs"].astype(float)
    mask = 数据["mask"].astype(bool)

    # 没显式给权重时按“最长缺口”自动选：长缺口靠邻站信息撑住（0.477），
    # 短缺口反而单通道更稳（0.169），这是 step9 两种权重各自的实测强项。
    最长 = max((l for _, l in 找缺口段(数据["mask"].astype(bool))), default=0)
    自动三通道 = (a.三通道 or 最长 >= 档1) and 默认三通道.exists() and 默认主表.exists()
    if a.权重 is None:
        权重路径 = str(默认三通道 if 自动三通道 else 默认权重)
        if not a.静默:
            print(f"      自动选权重：最长缺口 {最长} h → "
                  f"{'三通道' if 自动三通道 else '单通道'}")
    else:
        权重路径 = a.权重
    模型, 元 = 载模型(权重路径, 设备)
    L, H = int(元["L"]), int(元["H"])
    if int(元["输入特征"]) == 1 and 自动三通道:
        raise SystemExit("--三通道 指到了单通道权重，检查 --权重")
    if int(元["输入特征"]) > 1 and not 自动三通道:
        raise SystemExit("这份权重是多通道模型，请加 --三通道")

    if not a.静默:
        print(f"[1/3] 6 分潮调和分析（{Path(a.npz).name}）")
    潮汐 = 基线_调和分析(t, 观测, verbose=False)
    if int(元["输入特征"]) == 1:
        残差, mus, sds = [观测 - 潮汐], [float(元["mu"])], [float(元["sd"])]
    else:
        残差, mus, sds = 建三通道(观测, 潮汐, a.主表)
        if not a.静默:
            print("      三通道：本站 + van1 + Astoria（各用自己的残差标准化）")

    段列表 = 找缺口段(mask)
    if not a.静默:
        print(f"      缺口 {len(段列表)} 段，共 {int((~mask).sum()):,} 步；"
              f"最长 {max(l for _, l in 段列表) if 段列表 else 0} 步")

    if not a.静默:
        print(f"[2/3] 整块前向（历史 {L} 步 → 一次输出 ≤{H} 步）")
    补全, 距真, 段状态 = 逐段补全(模型, 潮汐, [c.copy() for c in 残差],
                                mus, sds, 段列表, L, H, 设备)

    标记 = 置信标记(距真)
    写 = ~np.isnan(补全)
    表 = pd.DataFrame({
        "时间": pd.to_datetime(t).strftime("%Y-%m-%d %H:%M"),
        "补全值": np.where(写, np.round(补全, 3), ""),
        "置信标记": 标记,
    })
    if a.区间:
        hw = 按滞后取q(距真)
        if hw is None:
            print("      没有 数据/不确定性.json，--区间 跳过（先跑 step12_不确定性.py）")
        else:
            表["下界"] = np.where(写, np.round(补全 - hw, 3), "")
            表["上界"] = np.where(写, np.round(补全 + hw, 3), "")
            if not a.静默:
                print(f"      95% 区间：按缺口滞后查表，半宽 "
                      f"{np.nanmin(hw):.2f}–{np.nanmax(hw):.2f} m")
    # 该补却没补出来的（历史不足）：标「无法补全」
    表.loc[~写 & ~mask, "置信标记"] = "无法补全"
    # 本来就是观测的点，不是“补出来”的，留空更容易扫读
    表.loc[mask, "置信标记"] = "" ""
    表.to_csv(a.出, index=False, encoding="utf-8-sig")
    if not a.静默:
        print(f"[3/3] 写出 {a.出}（{写.sum():,} 行有值）")

    计数 = pd.Series(标记[写]).value_counts()
    打印 = "  ".join(f"{k} {v:,}" for k, v in 计数.items())

    if "x_true" in 数据:
        真 = 数据["x_true"].astype(float)
        if not a.静默:
            print("\n对照（这份 npz 带真值，属合成考卷）：")
        for 名, 掩 in (("全缺口", ~mask & 写),
                       ("长缺口(>168h)", ~mask & 写 & (距真 > 档2)),
                       ("短缺口(≤24h)", ~mask & 写 & (距真 <= 档1))):
            if 掩.sum() < 2:
                continue
            指 = 评估(真[掩], 补全[掩])
            if not a.静默:
                print(f"    {名:14s} RMSE {指.rmse:.3f} m   MAE {指.mae:.3f} m"
                      f"   R² {指.r2:+.3f}   (n={int(掩.sum()):,})")

    说明 = {k: v for k, v in 段状态.items() if v == "无法补全"}
    if 说明 and not a.静默:
        print(f"\n有 {len(说明)} 段缺口因为前面不足 {L} 步真实历史而没补，"
              f"已在 CSV 里标为「无法补全」")

    if not a.静默:
        print(f"\n置信分布：{打印}")
        print("分档口径：距最近真实观测 ≤24 h 正常 / 24–168 h 低置信 / >168 h 仅参考")


if __name__ == "__main__":
    main()
