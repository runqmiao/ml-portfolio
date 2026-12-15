#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""LSTM 潮位补全 —— 项目全景图 v5（行高由字号精确推算，杜绝文字溢出/压字）"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle

plt.rcParams["font.sans-serif"] = ["Arial Unicode MS", "PingFang SC", "Heiti SC"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(ROOT, "数据")
INK, MUTED, GRID = "#1b2733", "#6b7c8c", "#dfe6ec"
BLUE, ORANGE, TEAL, RED = "#2f6f9f", "#d97706", "#0f8b7a", "#b93a32"
DARK = "#0f2233"

FIG_W, FIG_H = 16.0, 24.0
fig = plt.figure(figsize=(FIG_W, FIG_H), dpi=200, facecolor="white")
L, R = 0.042, 0.968

d_main = np.load(os.path.join(D, "水位_主表.npz"))
d_tr   = np.load(os.path.join(D, "训练结果.npz"), allow_pickle=True)
d_ac   = np.load(os.path.join(D, "验收结果.npz"), allow_pickle=True)
t, lv, st = d_main["time"], d_main["Lview"].astype(float), d_main["Sthelen"].astype(float)
gap_start, gap_len = 33910, 264

HEAD_H, GAP = 0.032, 0.014

def sec(y_top, num, title, sub):
    fig.text(L, y_top, num, fontsize=17, fontweight="bold", color=ORANGE, va="top")
    fig.text(L + 0.026, y_top + 0.001, title, fontsize=13.2, fontweight="bold", color=INK, va="top")
    fig.text(L + 0.026, y_top - 0.0205, sub, fontsize=8.6, color=MUTED, va="top")

def body(y_top, h, rects):
    bottom = y_top - HEAD_H - h
    out = []
    for r in rects:
        x, w = r[0], r[1]
        pad = r[2] if len(r) > 2 else 0.0
        out.append(fig.add_axes([x, bottom + pad, w, h - pad]))
    return out, bottom

class Col:
    """在给定 axes 上按“字号→行高”精确推算的竖排文字块"""
    def __init__(self, ax, h_fig):
        self.ax, self.h_in = ax, h_fig * FIG_H
    def step(self, fs, ls=1.55):
        return fs * ls / 72.0 / self.h_in
    def text(self, y, s, fs=8.2, color=INK, bold=False, ls=1.55, gap_after=0.012):
        self.ax.text(0.0, y, s, fontsize=fs, color=color, va="top", ha="left", linespacing=ls,
                fontweight="bold" if bold else "normal", transform=self.ax.transAxes)
        n = s.count("\n") + 1
        return y - n * self.step(fs, ls) - gap_after

# ================== 封面 ==================
fig.add_artist(Rectangle((0.0, 0.832), 1.0, 0.168, transform=fig.transFigure, fc=DARK, ec="none"))
fig.text(L, 0.962, "LSTM 海洋时序缺失补全", fontsize=29, fontweight="bold", color="white", va="center")
fig.text(L, 0.914,
         "Columbia River 河口 4 站 · 7 年逐时水位（61,368 点）· 卖点不是模型多大，而是「谁该负责什么」",
         fontsize=11.4, color="#a9c2d6", va="center")
fig.text(L, 0.872,
         "长缺口 0.477 m（R² 0.439）｜比最强物理基线 0.532 好 10%｜比递归 LSTM 1.014 好 53%｜短缺口 0.207 m 未牺牲",
         fontsize=10.2, color="#e8eff5", va="center")
for i, (v, lab) in enumerate([("0.477 m", "91 天缺口 RMSE"), ("0.439", "全场最高 R²"),
                             ("53%", "相对递归降幅"), ("8,523", "整块训练样本")]):
    x = 0.628 + i * 0.086
    fig.add_artist(FancyBboxPatch((x, 0.843), 0.080, 0.066, transform=fig.transFigure,
                                  boxstyle="round,pad=0.004,rounding_size=0.02",
                                  fc="#16344d", ec="#2f6f9f", lw=1.0))
    fig.text(x + 0.040, 0.888, v, ha="center", va="center", fontsize=12.5,
             fontweight="bold", color="#ffd08a")
    fig.text(x + 0.040, 0.858, lab, ha="center", va="center", fontsize=7.4, color="#b8cbdb")

# ================== 01 ==================
Y = 0.812
sec(Y, "01", "起点：一条干净 7 年的序列、一段真实缺口，以及「什么都不做」的最强对手",
    "4 站各 61,368 点逐时、零跳步零重复；Sthelen 的 264 h 真实缺口不参与训练，留作验收。右图：五基线在长缺口 12,696 个被挖点上的 RMSE。")
(ax1, ax2, axr), bot1 = body(Y, 0.106, [(0.098, 0.248, 0.018), (0.390, 0.202, 0.0), (0.634, 0.330, 0.0)])
ax1.plot(t, lv, lw=0.5, color=BLUE, alpha=0.9)
ax1.set_ylabel("水位 (m)", fontsize=8.6); ax1.set_ylim(0.1, 4.25)
ax1.set_xlabel("2003-01 → 2009-12（逐时）", fontsize=8.2)
ax1.tick_params(labelsize=7.6); ax1.grid(alpha=0.2, color=GRID); ax1.set_axisbelow(True)
ax1.text(0.02, 0.955, "Lview：4 站中唯一零缺失", transform=ax1.transAxes,
         fontsize=8.2, color=INK, fontweight="bold", va="top")
ax1.text(0.02, 0.893, "水位 = 天文潮 + 径流 + 增水", transform=ax1.transAxes,
         fontsize=7.9, color=MUTED, va="top", style="italic")

names = ["LOCF", "线性\n插值", "均值", "气候态", "调和分析\n6 分潮"]
vals, r2s = [0.803, 0.750, 0.637, 0.588, 0.532], [-0.590, -0.386, -0.000, 0.149, 0.303]
bars = ax2.bar(range(5), vals, color=["#c9d6e0"]*3 + ["#9fb6c6", ORANGE], width=0.58, zorder=3)
for b, v in zip(bars, vals):
    ax2.text(b.get_x() + b.get_width()/2, v + 0.018, "%.3f" % v, ha="center",
             fontsize=8.6, fontweight="bold", color=INK)
ax2.axhline(0.532, color=ORANGE, ls="--", lw=1.1, label="及格线 0.532")
ax2.set_xticks(range(5))
ax2.set_xticklabels(["%s\nR²%+.2f" % (n, r) for n, r in zip(names, r2s)], fontsize=7.2)
ax2.set_ylabel("RMSE (m)", fontsize=8.6); ax2.set_ylim(0, 0.95)
ax2.tick_params(axis="y", labelsize=7.6)
ax2.grid(axis="y", alpha=0.2, color=GRID); ax2.set_axisbelow(True)
ax2.legend(fontsize=6.9, frameon=False, loc="upper right")

axr.axis("off"); c = Col(axr, 0.106)
y = 1.0
y = c.text(y, "五基线给出的两条硬信息", 9.2, bold=True, gap_after=0.020)
y = c.text(y, "① LOCF 与线性插值的 R² 是负的——长缺口端点离均值远，\n"
              "   插值把整段拉成一条斜线，比直接猜均值还差。", 8.0)
y = c.text(y, "② 调和分析（6 分潮）0.532 最强，但只解释 39.9% 方差，\n"
              "   残差 std 0.441 m。", 8.0)
y = c.text(y, "→ 所以机会不是「用网络替换物理」，而是\n"
              "   「物理管潮汐、网络管残差」。", 8.2, ORANGE, True, gap_after=0.020)
y = c.text(y, "两个必须交代的数据决定：", 8.2, bold=True, gap_after=0.014)
c.text(y, "· 264 h 真实缺口不进训练，只做验收\n"
          "· Wauna 仅 35,064 点且起点未知，不并入", 7.6, MUTED)

# ================== 02 ==================
Y = bot1 - GAP
sec(Y, "02", "模型怎么搭：一次前向吐出整段缺口（Direct multi-horizon）",
    "历史 336 h → 调和分解 → 2 层 LSTM 学残差 → 一次输出 2,184 步（91 天）；推理时喂给模型的都是真实历史，不含自己的预测。")
(axA,), bot2 = body(Y, 0.078, [(L + 0.058, R - L - 0.066)])
axA.axis("off"); axA.set_xlim(0, 1); axA.set_ylim(0, 1)

def box(x, y, w, h, s, fc="white", ec=GRID, fs=8.2, color=INK, lw=1.1):
    axA.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.008,rounding_size=0.02",
                                 fc=fc, ec=ec, lw=lw))
    axA.text(x + w/2, y + h/2, s, ha="center", va="center", fontsize=fs, color=color, linespacing=1.45)

box(0.005, 0.40, 0.126, 0.40, "历史窗口 336 h\n\nLview + van1\n+ Astoria", "#eef5fa")
box(0.160, 0.605, 0.150, 0.27, "① 调和分析 6 分潮\n确定性、可外推", "#fdf0e0", ORANGE)
box(0.160, 0.245, 0.150, 0.27, "② 残差  x − 潮汐\nstd 0.428 m", "#eef5fa", BLUE)
box(0.355, 0.24, 0.196, 0.63, "残差网络\n\n2 层 LSTM｜hidden 64\n+ 线性输出\n\n50,497 → 192,392 参数", "#e8f1f7", BLUE)
box(0.605, 0.40, 0.174, 0.40, "一次输出 2,184 步\n（91 天整段）\n\n不做自回归\n不喂自己的预测", "#eaf5f1", TEAL)
box(0.838, 0.425, 0.150, 0.34, "水位 = 潮汐 + 残差\n\n0.477 m", "#fdf0e0", ORANGE, 8.6)

for x0, x1, yy in [(0.131, 0.160, 0.715), (0.131, 0.160, 0.375), (0.310, 0.355, 0.375),
                   (0.551, 0.605, 0.585), (0.779, 0.838, 0.585)]:
    axA.add_patch(FancyArrowPatch((x0, yy), (x1, yy), arrowstyle="-|>", mutation_scale=11,
                                  color=MUTED, lw=1.0))
axA.text(0.50, 0.155, "递归式（Step 6/7）：一步预测 → 塞回输入 → 再预测。训练见真值、推理见自己的预测 = exposure bias，滚 2,184 步后误差复利放大。",
         ha="center", fontsize=8.0, color=RED)
axA.text(0.50, 0.045, "整块式的理论保底：残差全预测成 0 就退化为纯潮汐 0.532，永远不会像递归那样发散到 R² = −1.53。",
         ha="center", fontsize=8.0, color=MUTED, style="italic")

# ================== 03 ==================
Y = bot2 - GAP
sec(Y, "03", "调试全过程：先证明代码没错，再发现「错的是范式」",
    "A 过拟合体检（600 样本、300 轮）：MSE 1.122 → 0.000435，第 28 轮越过判据线。B 误差随「距洞起点」增长：7 天内递归更准，7 天后崩。")
(axL, axM, axR), bot3 = body(Y, 0.104, [(0.098, 0.232, 0.018), (0.358, 0.258, 0.018), (0.648, 0.318, 0.0)])

ep = np.arange(1, len(d_tr["训史"]) + 1)
axL.semilogy(ep, d_tr["训史"], "-o", ms=2.6, color=BLUE, lw=1.4, label="训练 MSE")
axL.semilogy(ep, d_tr["验史"], "-s", ms=2.6, color=ORANGE, lw=1.4, label="验证 MSE")
best = int(d_tr["最优轮"])
axL.axvline(best, color=TEAL, ls=":", lw=1.0)
axL.axhline(0.005, color=RED, ls="--", lw=0.9)
axL.text(best + 0.3, 0.0022, "最佳第 %d 轮\n验证 0.00159" % best, fontsize=7.0, color=TEAL)
axL.text(1.0, 0.0066, "判据线 0.005", fontsize=7.0, color=RED)
axL.set_xlabel("轮次（早停耐心 4 / 上限 20）", fontsize=7.9)
axL.set_ylabel("MSE（对数）", fontsize=8.1)
axL.tick_params(labelsize=7.3); axL.grid(alpha=0.2, color=GRID); axL.set_axisbelow(True)
axL.legend(fontsize=6.8, frameon=False, loc="upper right")

lags = ["1–6 h", "7–24 h", "25–72 h", "73–168 h", "169–720 h", ">721 h"]
har, rec, blk = [0.455, 0.461, 0.447, 0.425, 0.526, 0.552], [0.116, 0.154, 0.195, 0.253, 0.554, 0.629], [0.174, 0.211, 0.232, 0.265, 0.479, 0.509]
x = np.arange(6)
axM.axvspan(2.55, 3.45, color="#f2f7fa", zorder=0)
axM.plot(x, har, "-o", color=ORANGE, lw=1.4, ms=3.4, label="调和分析（物理）")
axM.plot(x, rec, "-s", color=RED, lw=1.4, ms=3.4, label="递归（分解+递归）")
axM.plot(x, blk, "-^", color=BLUE, lw=1.8, ms=4.4, label="整块输出（最终）")
axM.set_xticks(x); axM.set_xticklabels(lags, fontsize=6.9)
axM.set_ylabel("RMSE (m)", fontsize=8.1); axM.set_ylim(0.05, 0.74)
axM.tick_params(axis="y", labelsize=7.3)
axM.grid(alpha=0.2, color=GRID); axM.set_axisbelow(True)
axM.legend(fontsize=6.6, frameon=False, loc="upper left")
axM.text(3.0, 0.662, "交叉带 3–7 天", ha="center", fontsize=7.2, color=MUTED)

axR.axis("off"); c = Col(axR, 0.104)
y = 1.0
y = c.text(y, "① 先排除「代码写错」", 8.7, bold=True, gap_after=0.008)
y = c.text(y, "600 样本硬训 300 轮：MSE 1.122 → 0.000435（RMSE 0.619 →\n"
              "0.012 m），第 28 轮越过判据线 → 容量够、管道通。", 7.7, gap_after=0.016)
y = c.text(y, "② 再定位「范式错了」", 8.7, bold=True, gap_after=0.008)
y = c.text(y, "递归在 7 天内比物理还准（0.116 vs 0.455），7 天后误差随\n"
              "滞后单调暴涨 → 是 exposure bias，不是容量不足。", 7.7, RED, gap_after=0.018)
for i, (nm, val, col) in enumerate([("② 分解 + 递归（潮汐归物理）", "0.573 m ｜ R² 0.191", "#c96a2c"),
                                    ("③ 整块输出（取消递归）", "0.477 m ｜ R² 0.439", BLUE)]):
    yy = 0.470 - i * 0.170
    axR.add_patch(FancyBboxPatch((0.0, yy - 0.110), 1.0, 0.130,
                                 boxstyle="round,pad=0.008,rounding_size=0.02",
                                 fc="white", ec=col, lw=1.2))
    axR.text(0.030, yy - 0.042, nm, fontsize=7.8, fontweight="bold", color=INK, va="center")
    axR.text(0.970, yy - 0.042, val, fontsize=7.8, fontweight="bold", color=col, va="center", ha="right")
c.text(0.075, "参数量只从 5.0 万涨到 19.2 万：精度翻倍靠训练目标的形式。", 7.7, ORANGE, True)

# ================== 04 ==================
Y = bot3 - GAP
sec(Y, "04", "最终成绩：长缺口赢基线，短缺口不牺牲",
    "长缺口 RMSE 0.477（R² 0.439，全场最高）；短缺口 0.207（与最优持平，没有为长缺口让路）。")
(ax4, axr4), bot4 = body(Y, 0.080, [(0.098, 0.412, 0.018), (0.575, 0.378, 0.0)])
m_names = ["调和分析", "递归\nLSTM", "分解\n+递归", "整块\n①单通道", "整块\n②三通道"]
long_v, short_v = [0.532, 1.014, 0.573, 0.540, 0.477], [0.419, 0.233, 0.209, 0.207, 0.213]
xx = np.arange(5); w = 0.36
b1 = ax4.bar(xx - w/2, long_v, w, color=["#e3c08a", "#e0a3a0", "#d9b48f", "#9dc0d6", BLUE],
             label="长缺口（30–91 天）", zorder=3)
b2 = ax4.bar(xx + w/2, short_v, w, color="#cfe3da", label="短缺口（6–144 h）", zorder=3)
for b in list(b1) + list(b2):
    ax4.text(b.get_x() + b.get_width()/2, b.get_height() + 0.018, "%.3f" % b.get_height(),
             ha="center", fontsize=7.0, color=INK, fontweight="bold")
ax4.set_xticks(xx); ax4.set_xticklabels(m_names, fontsize=7.0)
ax4.set_ylabel("RMSE (m)", fontsize=8.6); ax4.set_ylim(0, 1.20)
ax4.tick_params(axis="y", labelsize=7.6)
ax4.grid(axis="y", alpha=0.2, color=GRID); ax4.set_axisbelow(True)
ax4.legend(fontsize=7.0, frameon=False, loc="upper left")

axr4.axis("off"); c = Col(axr4, 0.080)
y = 1.0
y = c.text(y, "三通道为什么值钱", 8.7, bold=True, gap_after=0.010)
y = c.text(y, "单通道 0.540 → 三通道 0.477（并入 van1、Astoria 邻站），\n"
              "与 STDiff 论文「外生信号缺失是性能下降最大来源」一致。", 7.8, gap_after=0.018)
y = c.text(y, "代价（必须写进报告）", 8.7, RED, True, gap_after=0.008)
y = c.text(y, "要求「历史 336 h + 未来 2,184 h」全部无缺测，样本 34,728 →\n"
              "8,523；15 轮收敛，没法再靠堆数据提升，且三站必须同时在线。", 7.8, MUTED, gap_after=0.018)
c.text(y, "短缺口仍选单通道：多站增益已饱和（0.207 → 0.213 略差），\n部署成本却翻倍。", 7.8, ORANGE, True)

# ================== 05 ==================
Y = bot4 - 0.028
sec(Y, "05", "业务验收：真实缺口没有真值，只能做一致性检验",
    "Sthelen 站 2006-11-13 22:00 起 264 h；模型训练数据严格止于 2006-01-01，等于让模型去补它从没见过的一个月。")
(ax5, axr5), bot5 = body(Y, 0.086, [(0.098, 0.412, 0.018), (0.575, 0.378, 0.0)])
seg = slice(gap_start - 24*45, gap_start + gap_len + 24*25)
ax5.plot(t[seg], st[seg], lw=0.9, color=TEAL, label="Sthelen 观测")
ax5.plot(t[seg], d_ac["分解B"].astype(float)[seg], lw=1.3, color=ORANGE, label="模型补全")
ax5.axvspan(t[gap_start], t[gap_start + gap_len - 1], color="#fbeaea", zorder=0)
ax5.set_ylabel("水位 (m)", fontsize=8.6)
ax5.set_xlabel("缺口前后各约 1 个月", fontsize=8.2)
ax5.tick_params(labelsize=7.6); ax5.grid(alpha=0.2, color=GRID); ax5.set_axisbelow(True)
ax5.legend(fontsize=7.0, frameon=False, loc="upper left")
ax5.text(0.45, 0.94, "粉区 = 观测自身缺失", transform=ax5.transAxes, fontsize=7.0, color=RED,
         bbox=dict(fc="white", ec="none", alpha=0.85, pad=2))

axr5.axis("off"); c = Col(axr5, 0.086)
y = 1.0
y = c.text(y, "三项一致性的实测判读", 8.7, bold=True, gap_after=0.010)
y = c.text(y, "① 边界衔接  首 0.079 / 末 0.210 m（正常单步 std 0.120）→ 可接受", 7.6, gap_after=0.012)
y = c.text(y, "② 跨站一致性  0.654 / 0.522（正常 0.911 / 0.975）→ 明显退化", 7.6, gap_after=0.012)
y = c.text(y, "③ 分布合理性  均值 1.897 vs 1.252；std 0.237 vs 0.453 → 偏高、过平滑", 7.6, gap_after=0.018)
y = c.text(y, "结论：只能算「低置信度平滑估计」，不能当观测用。病根已定位：\n"
              "潮汐常数项用 2005 年拟合，2006-11 河段平均水位已抬高约 0.6 m。", 7.6, ORANGE, True, gap_after=0.016)
c.text(y, "两个只在验收阶段暴露的坑：掩码语义写反（True=保留/False=考题），\n"
          "写反后 LOCF 拿到 RMSE 0.000 却不报错；考题撞 2006-01 特大洪水，\n"
          "全场 R² 转负、排名失真。", 7.2, MUTED)

# ================== 06 ==================
Y = bot5 - 0.022
sec(Y, "06", "四条能写进结论的发现 + 三条必须写进报告的边界",
    "这个项目最值钱的不是 0.477，而是「知道它什么时候不可靠」。")
(ax6,), bot6 = body(Y, 0.054, [(L + 0.048, R - L - 0.052)])
ax6.axis("off"); ax6.set_xlim(0, 1); ax6.set_ylim(0, 1)
concl = [("① 任务必须分解", "单模型同时学确定性潮汐与随机残差，7 天后必然崩（R² −1.53）。"),
         ("② 没有全能冠军", "短缺口 0.207、长缺口 0.477；递归只在 7 天内占优。"),
         ("③ 漂移是被范式治好的", "参数量 5 万→19 万，精度翻倍；变的是训练目标形式。"),
         ("④ 边界要主动标出", "Sthelen 天潮仅 11.3%，调和分析在那里反而最差——是适用边界。")]
for i, (k, v) in enumerate(concl):
    x0 = 0.0 if i % 2 == 0 else 0.505
    yy = 1.0 if i < 2 else 0.56
    ax6.text(x0, yy, k, fontsize=8.5, fontweight="bold", color=BLUE, va="top")
    ax6.text(x0, yy - 0.165, v, fontsize=7.5, color=INK, va="top")
ax6.text(0.0, 0.10, "诚实声明：① Step 3 调和分析用全序列拟合（非因果），交付须另做因果版（实测非因果仅多 −2.6% 收益）；"
                    "② 缺失机制只覆盖 MCAR 与块缺失，未做 MNAR；③ 长缺口缺失率 20.69% 偏高，不参与训练。",
         fontsize=7.0, color=RED, va="top")

out = os.path.join(ROOT, "项目全景图_LSTM潮位补全.png")
fig.savefig(out, dpi=200, facecolor="white")
print("已输出：", out)
