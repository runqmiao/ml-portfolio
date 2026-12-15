"""121 追查"时均场"的物理属性（r08）。

四问：它从哪来（时间演变）、长什么样（垂向剖面）、是不是净输运（Q(x)）、
以及为什么它在能量里占那么大（σ 层厚度权重）。
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import rcParams
from pathlib import Path

rcParams["font.sans-serif"] = ["PingFang HK", "Heiti TC", "Songti SC", "Arial Unicode MS", "SimHei"]
rcParams["axes.unicode_minus"] = False

ROOT = Path(__file__).resolve().parents[1]
CASE = "schism_2dv_r08"
d = np.load(ROOT / "data/ml" / f"{CASE}.npz")
u = d["u"].astype("f8"); z = d["z"].astype("f8"); H = d["H"].astype("f8")
x = d["x_km"].astype("f8"); t = d["t"].astype("f8")
dt_h = (t[1] - t[0]) * 24.0
nt, nx, nz = u.shape

# 层厚：底边界 -H，逐层界面 z
dz = np.diff(np.concatenate([(-H)[None, None, :].transpose(0, 2, 1) * np.ones((nt, 1, 1)), z], axis=2), axis=2)
dz = np.maximum(dz, 0)
w = dz / (dz.sum(2, keepdims=True) + 1e-30)

sel = t >= 4.0                          # t 的单位是天；与 120 一致取 t>=4 d
Q = (u * dz).sum(2)                     # 单宽输运 m^2/s
ubc = u - (u * dz).sum(2, keepdims=True) / dz.sum(2, keepdims=True)
um = ubc[sel].mean(0)                   # 斜压时均 = 训练目标里的"时均场"
Qm = Q[sel].mean(0)
jdeep, jshal = 240, 1

fig = plt.figure(figsize=(13.5, 9))
gs = fig.add_gridspec(2, 2, hspace=0.32, wspace=0.24)

# (a) 时间演变：三个位置
ax = fig.add_subplot(gs[0, 0])
for j, lv, lab, c in [(jdeep, nz - 1, "深端 x=321 km 表层", "tab:blue"),
                      (jshal, nz - 1, "浅端 x=1 km 表层", "tab:red"),
                      (jshal, nz // 3, "浅端 x=1 km 中层", "tab:orange")]:
    ax.plot(t, u[:, j, lv], color=c, lw=1.6, label=lab)
ax.axvline(4, color="0.6", ls="--", lw=1)
ax.text(4.1, ax.get_ylim()[1] * 0.9, "训练窗口起点", fontsize=8, color="0.4")
ax.set_xlabel("时间 / d"); ax.set_ylabel("u / (m s$^{-1}$)")
ax.set_title("(a) 时均流的时间演变：1 天内建立，之后不衰减", fontsize=10)
ax.legend(fontsize=8, frameon=False); ax.grid(alpha=0.25)

# (b) 垂向剖面：用相对水深作纵轴，否则浅端 40 m 会被压成一条线
ax = fig.add_subplot(gs[0, 1])
for j, lab, c in [(jshal, "浅端 x=1 km (H=40 m)", "tab:red"),
                  (120, "中段 x=161 km (H=1310 m)", "tab:green"),
                  (jdeep, "深端 x=321 km (H=2916 m)", "tab:blue")]:
    zz = (z[sel, j, :] + H[j]) / H[j]
    ax.plot(um[j], zz.mean(0), color=c, lw=1.8, marker="o", ms=2.2, label=lab)
ax.axvline(0, color="0.75", lw=0.8)
ax.set_xlabel("斜压时均 u / (m s$^{-1}$)"); ax.set_ylabel("相对水深（0=底，1=表）")
ax.set_ylim(-0.02, 1.02)
ax.set_title("(b) 斜压时均剖面（训练目标）", fontsize=10)
ax.legend(fontsize=8, frameon=False); ax.grid(alpha=0.25)

# (c) 单宽输运 Q(x)
ax = fig.add_subplot(gs[1, 0])
ax.plot(x[2:-2], Qm[2:-2], color="tab:purple", lw=1.8, label="时均单宽输运 $\\bar Q(x)$（正压）")
ax.axhline(0, color="0.7", lw=0.8)
ax.axhline(Qm.mean(), color="tab:red", lw=1.0, ls="--", label="均值 %.1f m$^2$/s" % Qm.mean())
ax.set_xlabel("断面距离 / km"); ax.set_ylabel("$\\bar Q$ / (m$^2$ s$^{-1}$)")
ax.set_title("(c) 正压净输运 ≈ -22 m$^2$/s：非物理，训练前已减掉", fontsize=10)
ax2 = ax.twinx(); ax2.plot(x, H, color="0.5", lw=1.0, ls=":"); ax2.set_ylabel("水深 / m", color="0.5")
ax.legend(fontsize=7.5, frameon=False, loc="lower left"); ax.grid(alpha=0.25)

# (d) 累计占比：从表层往下数
ax = fig.add_subplot(gs[1, 1])
th = dz[sel].mean((0, 1)); th = th / th.sum()
var = (ubc[sel] ** 2).mean((0, 1)); var = var / var.sum()
k = np.arange(1, nz + 1)
ax.plot(k, 100 * np.cumsum(th[::-1]), color="0.55", lw=2, label="累计水柱厚度")
ax.plot(k, 100 * np.cumsum(var[::-1]), color="tab:red", lw=2, label="累计方差（未加权）")
ax.axvline(10, color="tab:blue", ls="--", lw=1)
ax.annotate("顶部 10 层：\n厚度 0.2%、方差 38%", xy=(10, 38), xytext=(20, 24),
            fontsize=8.5, color="tab:blue",
            arrowprops=dict(arrowstyle="->", color="tab:blue", lw=1))
ax.set_xlabel("从表层往下数的层数"); ax.set_ylabel("累计占比 / %")
ax.set_title("(d) σ 层在近表极薄，未加权方差被它支配", fontsize=10)
ax.legend(fontsize=8, frameon=False); ax.grid(alpha=0.25)

fig.suptitle("r08 时均场追查：斜压剪切长期存在、正压分量是假输运；σ 层权重同时失控", fontsize=12)
out = ROOT / "results/mean_flow_diag.png"
fig.savefig(out, dpi=200, bbox_inches="tight")
fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight")
print("saved", out)
print("时均单宽输运 均值 %.2f m^2/s，范围 [%.2f, %.2f]" % (Qm.mean(), Qm.min(), Qm.max()))
ubt = (u * dz).sum(2) / dz.sum(2)
print("正压(深度平均)u 时均：浅端 %.2f m/s、深端 %.2f m/s；斜压时均深端表层 %.2f" % (
    ubt[sel, jshal].mean(), ubt[sel, jdeep].mean(), um[jdeep, -1]))
print("顶部10层 厚度占比 %.2f%%  方差占比 %.1f%%" % (100 * th[51:].sum(), 100 * var[51:].sum()))
a = ubc[(t >= 4) & (t < 6)].mean(0); b = ubc[(t >= 6) & (t < 8)].mean(0)
print("斜压时均 前后半段：幅度 %.3f vs %.3f，相关 %.3f" % (
    np.abs(a).mean(), np.abs(b).mean(),
    float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))))
print("时均占能 未加权 %.0f%%  体积加权 %.0f%%" % (
    100 * (um ** 2).mean() / (ubc[sel] ** 2).mean(),
    100 * (w[sel] * um ** 2).sum() / (w[sel] * ubc[sel] ** 2).sum()))
