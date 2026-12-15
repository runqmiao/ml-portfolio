# -*- coding: utf-8 -*-
"""统一绘图样式。

macOS 上 matplotlib 自带的 DejaVu Sans 可能没被注册（本机就没有），
一旦有文本触发 mathtext 解析，就会抛
    ValueError: Failed to find font DejaVu Sans ... fallback disabled
即使你根本没写公式。所以这里把 mathtext 也指定到一个确实存在的字体上。
"""
from __future__ import annotations

import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm

# PingFang HK 是港版字体，部分简体字（如「稳」）没有字形，
# 必须把简体字体的名字放进 font.family 列表里，matplotlib 才会逐字回退。
CJK = ["PingFang HK", "Hiragino Sans GB", "Heiti TC", "Arial Unicode MS", "Arial"]


def _register_bundled():
    """把 matplotlib 自带的 DejaVu 注册进字体管理器。

    本机的 font cache 里没有 DejaVu，导致任何 log 轴刻度（形如 10^{-1} 的 mathtext）
    都会抛 "Failed to find font DejaVu Sans"。字体文件其实一直在 mpl-data 里，
    只是没被扫到 —— 手动 addfont 一次即可。
    """
    d = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
    if d.is_dir():
        for f in d.glob("DejaVu*.ttf"):
            try:
                fm.fontManager.addfont(str(f))
            except Exception:
                pass


def setup():
    _register_bundled()
    plt.rcParams["font.sans-serif"] = CJK + ["DejaVu Sans"]
    plt.rcParams["font.family"] = CJK + ["DejaVu Sans"]   # 列表 = 逐字回退，缺字自动换下一个
    plt.rcParams["axes.unicode_minus"] = False
    # DejaVu 已注册，mathtext 直接用自带的 dejavusans 最稳（避免 cmsy10 / cmr10 缺失告警）
    plt.rcParams["mathtext.fontset"] = "dejavusans"
    plt.rcParams["figure.dpi"] = 150