# -*- coding: utf-8 -*-
"""
============================================================
app.py —— LSTM 潮位缺口补全 · 演示界面
============================================================

跑法：
    ~/anaconda3/envs/celt_env/bin/python app.py
    浏览器打开 http://127.0.0.1:7860

三个面板：
    左：选预置考卷（长缺口 / 短缺口）或上传自己的 npz
    右上：补全曲线 + 95% 共形区间（有真值时叠真值）
    右下：指标 + CSV 下载

输入 npz 约定（与项目其它脚本一致）：
    time   时间数组
    x_obs  观测序列，缺测处为 NaN
    mask   True = 该步有真实观测
    x_true 可选，有则报对照指标
============================================================
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplfix")

import numpy as np
import pandas as pd
import torch
import matplotlib

matplotlib.use("Agg")
from matplotlib import rcParams
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))

from predict import (找缺口段, 载模型, 建三通道, 逐段补全,    # noqa: E402
                     默认权重, 默认三通道, 默认主表)
from src.baselines import 基线_调和分析                     # noqa: E402
from src.metrics import 评估                               # noqa: E402
from src.models import 选择设备                             # noqa: E402

rcParams["font.sans-serif"] = ["PingFang HK", "Heiti TC", "Songti SC", "Arial Unicode MS"]
rcParams["axes.unicode_minus"] = False

预置 = {
    "长缺口（30–91 天）": BASE / "数据" / "缺损_长缺口.npz",
    "短缺口（6–144 h）": BASE / "数据" / "缺损_短缺口.npz",
}
区间文件 = {
    "长缺口（30–91 天）": BASE / "数据" / "不确定性.json",
    "短缺口（6–144 h）": BASE / "数据" / "不确定性_短缺口.json",
}
滞后边 = [1, 24, 72, 168, 336, 720, 1200, 10 ** 9]
组名 = ["1–24", "24–72", "72–168", "168–336", "336–720", "720–1200", ">1200"]

_模型缓存 = {}
设备 = None


def 取设备():
    global 设备
    if 设备 is None:
        设备 = 选择设备()
    return 设备


def 取模型(三通道):
    key = bool(三通道)
    if key not in _模型缓存:
        路径 = 默认三通道 if key else 默认权重
        _模型缓存[key] = 载模型(str(路径), 取设备())
    return _模型缓存[key]


def 取半宽(距, 表路径):
    """按滞后查共形半宽；表不存在就返回全 nan。"""
    if not Path(表路径).exists():
        return np.full(len(距), np.nan)
    q = json.load(open(表路径, encoding="utf-8")).get("cf_q", {})
    hw = np.full(len(距), np.nan)
    for i, (lo, hi) in enumerate(zip(滞后边[:-1], 滞后边[1:])):
        m = (距 >= lo) & (距 < hi)
        hw[m] = q.get(组名[i], np.nan)
    return hw


def smape(真, 预):
    好 = np.isfinite(真) & np.isfinite(预)
    if 好.sum() == 0:
        return float("nan")
    return float(np.mean(2 * np.abs(预[好] - 真[好]) /
                        (np.abs(预[好]) + np.abs(真[好]) + 1e-9)) * 100)


def 跑(考卷名, 上传, 三通道):
    路径 = Path(上传) if 上传 else 预置.get(考卷名, 预置["长缺口（30–91 天）"])
    表 = 区间文件.get(考卷名, 区间文件["长缺口（30–91 天）"])

    数据 = np.load(路径, allow_pickle=True)
    for k in ("time", "x_obs", "mask"):
        if k not in 数据:
            return None, f"**读不了这份 npz**：缺 `{k}` 字段。需要 time / x_obs / mask。", None
    t = 数据["time"]
    观测 = 数据["x_obs"].astype(float)
    mask = 数据["mask"].astype(bool)
    真 = 数据["x_true"].astype(float) if "x_true" in 数据 else None

    模型, 元 = 取模型(三通道)
    L, H = int(元["L"]), int(元["H"])
    潮汐 = 基线_调和分析(t, 观测, verbose=False)
    if int(元["输入特征"]) == 1:
        残差, mus, sds = [观测 - 潮汐], [float(元["mu"])], [float(元["sd"])]
    else:
        残差, mus, sds = 建三通道(观测, 潮汐, str(默认主表))

    段列表 = [(s, l) for s, l in 找缺口段(mask) if s >= L]
    if not 段列表:
        return None, "**没有可补的缺口**：要么没缺测，要么缺口前不足 336 步真实历史。", None

    补全, 距真, _ = 逐段补全(模型, 潮汐, [c.copy() for c in 残差],
                             mus, sds, 段列表, L, H, 取设备())
    半宽 = 取半宽(距真, 表)

    # ---- 图：聚焦最长缺口的前 14 天（全画会挤成竖条） ----
    起, 长 = 段列表[0]          # 只展示第一段，稳定可预期
    pad = 72
    显示长 = min(长, 24 * 14)
    a, b = max(0, 起 - pad), min(len(t), 起 + 显示长)
    idx = np.arange(a, b)
    tt = pd.to_datetime(t[a:b])

    图, 轴 = plt.subplots(2, 1, figsize=(10, 6.2),
                         gridspec_kw={"height_ratios": [1, 2.6]})
    # 上：整段概览
    轴[0].plot(pd.to_datetime(t), np.where(mask, 观测, np.nan),
               color="#555555", lw=0.5, label="观测")
    轴[0].plot(pd.to_datetime(t), np.where(~mask, 补全, np.nan),
               color="#b03a2e", lw=0.7, label="补全")
    轴[0].axvspan(tt[0], tt[-1], color="#f0a04b", alpha=0.18)
    轴[0].set_title("整段概览（橙底 = 下方放大的第 1 段缺口）", fontsize=9)
    轴[0].legend(fontsize=7, frameon=False, ncol=3, loc="upper right")
    轴[0].tick_params(labelsize=7)

    # 下：放大 + 区间
    观 = np.where(mask[a:b], 观测[a:b], np.nan)
    补 = np.where(~mask[a:b], 补全[a:b], np.nan)
    上界 = 补 + 半宽[a:b]
    下界 = 补 - 半宽[a:b]
    轴[1].fill_between(tt, 下界, 上界, color="#f0a04b", alpha=0.30, label="95% 共形区间")
    轴[1].plot(tt, 观, color="#2a2a2a", lw=1.3, label="真实观测")
    轴[1].plot(tt, 补, color="#b03a2e", lw=1.5, label="LSTM 补全")
    if 真 is not None:
        轴[1].plot(tt, 真[a:b], color="#2a6f2a", lw=1.0, ls="--", label="真值（考卷）")
    轴[1].axvspan(pd.to_datetime(t[起]), pd.to_datetime(t[min(起 + 长 - 1, b - 1)]),
                  color="#b03a2e", alpha=0.06)
    轴[1].set_title(f"缺口放大（前 {显示长 // 24} 天）：补全值、95% 区间与真值", fontsize=9)
    轴[1].legend(fontsize=7, frameon=False, ncol=4, loc="upper right")
    轴[1].tick_params(labelsize=7)
    图.tight_layout()

    # ---- 指标 ----
    写 = ~np.isnan(补全) & ~mask
    行 = [
        f"**{Path(路径).name}**：{len(段列表)} 段可补，共补出 {int(写.sum()):,} 步；"
        f"模型 {'三通道' if int(元['输入特征']) > 1 else '单通道'}，历史 {L} 步 / 一次输出 ≤{H} 步"
    ]
    if 真 is not None and 写.sum() > 10:
        指 = 评估(真[写], 补全[写])
        sm = smape(真[写], 补全[写])
        好 = 写 & np.isfinite(半宽)
        覆盖 = float((np.abs(真[好] - 补全[好]) <= 半宽[好]).mean()) if 好.sum() else float("nan")
        行.append(
            f"**对照真值**：RMSE **{指.rmse:.3f} m** ｜ MAE {指.mae:.3f} m ｜ "
            f"R² **{指.r2:+.3f}** ｜ SMAPE {sm:.1f}% ｜ 95% 区间覆盖 **{100 * 覆盖:.1f}%**"
        )
    hw_ok = 半宽[写]
    行.append(
        f"**区间半宽**：{np.nanmin(hw_ok):.2f}–{np.nanmax(hw_ok):.2f} m（按缺口滞后查表）；"
        f"这是边际 95%，不承诺每段都 95%"
    )

    # ---- CSV ----
    表df = pd.DataFrame({
        "时间": pd.to_datetime(t).strftime("%Y-%m-%d %H:%M"),
        "补全值": np.where(写, np.round(补全, 3), ""),
        "下界95": np.where(写, np.round(补全 - 半宽, 3), ""),
        "上界95": np.where(写, np.round(补全 + 半宽, 3), ""),
        "类型": np.where(mask, "观测", np.where(写, "补全", "")),
    })
    out = Path(tempfile.mkdtemp()) / "补全结果.csv"
    表df.to_csv(out, index=False, encoding="utf-8-sig")

    return 图, "\n\n".join(行), str(out)


def main():
    import gradio as gr

    with gr.Blocks(title="LSTM 潮位缺口补全") as demo:
        gr.Markdown(
            "# LSTM 潮位缺口补全 · 演示\n"
            "分解建模（调和潮汐 + LSTM 残差）+ 整块 direct multi-horizon 输出 + 共形 95% 区间。\n\n"
            "长缺口 RMSE **0.477 m**（R² 0.439），短缺口 **0.207 m**；区间短缺口交叉覆盖 **93.8%**。"
        )
        with gr.Row():
            with gr.Column(scale=1):
                考卷 = gr.Radio(list(预置.keys()), value="长缺口（30–91 天）", label="预置考卷")
                上传 = gr.File(label="或上传 npz（time / x_obs / mask，可选 x_true）",
                              file_types=[".npz"])
                三 = gr.Checkbox(value=True, label="用三通道（本站 + van1 + Astoria，长缺口推荐）")
                钮 = gr.Button("开始补全", variant="primary")
                gr.Markdown(
                    "<small>说明：单通道模型只需本站序列；三通道要求输入与 "
                    "`数据/水位_主表.npz` 等长。区间表按考卷自动选。</small>"
                )
            with gr.Column(scale=2):
                图 = gr.Plot(label="补全结果")
                指标 = gr.Markdown()
                文件 = gr.File(label="下载 CSV（补全值 + 上下界）")

        钮.click(跑, [考卷, 上传, 三], [图, 指标, 文件])

    demo.launch(server_name="127.0.0.1", server_port=7860, show_error=True)


if __name__ == "__main__":
    main()
