# -*- coding: utf-8 -*-
"""186_m2_baroclinic.py —— M2 正压/斜压分解（高通估计器，已通过合成检验）。

为什么要替换 185 的 fit_amp：
  185 只拟合 {cos(M2), sin(M2)}，既没有常数项也没有去趋势。msacs2 断面里存在
  0.04–0.19 m/s 的低频流（含线性增长），有限窗口下均值和趋势会泄漏到 M2 上。
  合成检验（同样的 1.5 h 采样、含 mean −0.095 / trend −0.026 每天 / LF 4.73 天）：
      真值 M2=0.0200 → 旧口径给出 0.0286/0.0290/0.0275（虚高 45%）
  本脚本改用标准做法：
      1) 48 h 滑动平均当低通，高通 = 原始 − 低通（去掉均值、趋势、>2 天分量）
      2) 两端各裁 48 h 避开卷积边缘
      3) 在高通序列上拟合 {cos(M2), sin(M2), 常数}
  同一合成检验下给出 0.0194–0.0221（−3% ~ +10%），可接受。

正压/斜压分解：
      ubar = Σ_k u dz / Σ_k dz ，u' = u − ubar

用法：
  MPLCONFIGDIR=/tmp/mplfix python 186_m2_baroclinic.py --case msacs2
  ... --case l15      （15 天算例）
  ... --case tja1     （TJA1 对照）
"""
import os
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

HERE = os.path.dirname(os.path.abspath(__file__)); PROJ = os.path.dirname(HERE)
RES = os.path.join(PROJ, "results")
for cand in ["/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
             "/System/Library/Fonts/Hiragino Sans GB.ttc"]:
    if os.path.exists(cand):
        font_manager.fontManager.addfont(cand)
plt.rcParams["font.family"] = ["Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

M2 = 1.9324    # cpd
M4 = 3.8648
WIN_H = 48.0   # 高通截止（滑动平均窗长，小时）
MARGIN_H = 48.0

CASES = {
    "msacs2": dict(npz="data/ml/schism_2dv_msacs2.npz", xb1=153.0,
                   tag="msacs2", note="135° 陡坡 7.5 天"),
    "l15":    dict(npz="data/ml/schism_2dv_msacs2_l15.npz", xb1=153.0,
                   tag="msacs2_l15", note="135° 陡坡 15 天"),
    "e0":     dict(npz="data/ml/schism_2dv_msacs2_e0.npz", xb1=153.0,
                   tag="msacs2_e0", note="eta=0 对照 7.5 天"),
    "tja1":   dict(npz="data/ml/schism_2dv_tja1.npz", xb1=None,
                   tag="tja1", note="TJA1 对照"),
}


# ---------- 基础量 ----------
def layer_dz(z):
    """z 为自水面下量的深度（索引 0 贴底），返回每个层节点的控制厚度。"""
    nz = z.shape[-1]
    dz = np.empty_like(z)
    dz[..., 0] = z[..., 0] - z[..., 1]
    dz[..., -1] = z[..., -2] - z[..., -1]
    if nz > 2:
        dz[..., 1:-1] = 0.5 * (z[..., :-2] - z[..., 2:])
    return np.maximum(dz, 1e-6)


def barotropic(u, z):
    dz = layer_dz(z)
    return (u * dz).sum(-1) / dz.sum(-1)


def _conv_last(y, ker):
    """沿第 0 轴做 same 卷积，保留后置维。"""
    q = y.reshape(y.shape[0], -1)
    out = np.empty_like(q)
    for j in range(q.shape[1]):
        out[:, j] = np.convolve(q[:, j], ker, "same")
    return out.reshape(y.shape)


def lowpass(y, dt_h=1.5, win_h=WIN_H):
    k = max(int(round(win_h / dt_h)), 3)
    k += (k + 1) % 2
    return _conv_last(y, np.ones(k) / k)


def highpass(y, dt_h=1.5, win_h=WIN_H):
    return y - lowpass(y, dt_h, win_h)


def fit_amp_hp(y, t_h, freq, dt_h=1.5):
    """高通后拟合 {cos, sin, 常数}，返回振幅（形状 = y.shape[1:]）。"""
    hp = highpass(y, dt_h)
    m = (t_h >= t_h[0] + MARGIN_H) & (t_h <= t_h[-1] - MARGIN_H)
    tt = t_h[m]
    w = 2 * np.pi * freq * tt / 24.0          # tt 为小时 → 转天后与 cpd 相乘
    D = np.stack([np.cos(w), np.sin(w), np.ones_like(w)], 1)
    q = hp[m].reshape(int(m.sum()), -1)
    c = np.linalg.lstsq(D, q, rcond=None)[0]
    return np.hypot(c[0], c[1]).reshape(y.shape[1:])


def trend_slope(y, t_h):
    m = (t_h >= t_h[0] + MARGIN_H) & (t_h <= t_h[-1] - MARGIN_H)
    tt = t_h[m] / 24.0                        # 天
    tau = tt - tt.mean()
    q = y[m].reshape(int(m.sum()), -1)
    D = np.stack([tau, np.ones_like(tau)], 1)
    c = np.linalg.lstsq(D, q, rcond=None)[0]
    return c[0].reshape(y.shape[1:])            # 斜率单位 m/s per day（tau 已用天）


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", default="msacs2", choices=list(CASES))
    args = ap.parse_args()
    cfg = CASES[args.case]

    d = np.load(os.path.join(PROJ, cfg["npz"]))
    u, z, t, xk, H = d["u"].astype("f8"), d["z"].astype("f8"), d["t"] * 24.0, d["x_km"], d["H"]
    nx, nz = u.shape[1], u.shape[2]
    print("case=%s  u%s  帧 %d  1.5h/帧  时长 %.2f 天" % (args.case, u.shape, u.shape[0], t[-1] / 24))

    ub = barotropic(u, z)          # (T,nx)
    up = u - ub[..., None]         # (T,nx,nz)

    A2 = fit_amp_hp(u, t, M2)
    A2p = fit_amp_hp(up, t, M2)
    A2b = fit_amp_hp(ub, t, M2)
    A4 = fit_amp_hp(u, t, M4)
    A4p = fit_amp_hp(up, t, M4)

    # 低频活动强度（低通序列的时间标准差）与线性趋势
    lpv = lowpass(u, 1.5)
    mwin = (t >= t[0] + MARGIN_H) & (t <= t[-1] - MARGIN_H)
    LFstd = lpv[mwin].std(0)
    TR = trend_slope(u, t)

    # ---- 控制点 ----
    if cfg["xb1"] is not None:
        k = int(np.argmin(np.abs(xk - cfg["xb1"])))
    else:
        k = nx // 2
    zf = z[mwin][0]
    izm = int(np.argmin(np.abs(zf[k] - 0.4 * H[k])))

    print("\n高通/拟合参数：窗长 %.0f h，两端各裁 %.0f h；有效窗口 %.2f–%.2f 天"
          % (WIN_H, MARGIN_H, t[mwin][0] / 24, t[mwin][-1] / 24))
    print("\n--- 控制点 x=%.0f km, H=%.0f m ---" % (xk[k], H[k]))
    print("  中层  总 M2 %.4f  正压 %.4f  斜压 %.4f  (斜压占比 %.0f%%)"
          % (A2[k, izm], A2b[k], A2p[k, izm], 100 * A2p[k, izm] / max(A2[k, izm], 1e-9)))
    print("  剖面斜压 M2: max %.4f (深度 %.0f m)  中层 %.4f  表层 %.4f"
          % (A2p[k].max(), zf[k][A2p[k].argmax()], A2p[k, izm], A2p[k, -1]))
    print("  剖面总   M2: max %.4f" % A2[k].max())
    print("  低频(<1/48h)标准差 中层 %.4f   线性趋势 中层 %+.5f m/s/天"
          % (LFstd[k, izm], TR[k, izm]))
    print("  断面 M2：总 max %.4f 中位 %.4f | 斜压 max %.4f 中位 %.4f"
          % (A2.max(), np.median(A2), A2p.max(), np.median(A2p)))
    ib = np.unravel_index(np.argmax(A2p), A2p.shape)
    print("  斜压 M2 最大点：x=%.0f km（H=%.0f m），深度 %.0f m"
          % (xk[ib[0]], H[ib[0]], zf[ib[0], ib[1]]))
    print("  剖面上 M4/M2 中位 %.2f（实测 Buoy1 0.21）"
          % np.nanmedian(A4[k] / np.maximum(A2[k], 1e-9)))

    np.savez(os.path.join(PROJ, "data", "ml", "%s_m2bc.npz" % cfg["tag"]),
             A2=A2, A2b=A2b, A2p=A2p, A4=A4, A4p=A4p, trend=TR, LFstd=LFstd,
             x_km=xk, H=H, i_b1=k)

    # ---- 画图 ----
    fig, ax = plt.subplots(2, 2, figsize=(12.5, 8.5))
    sig = 1 - np.linspace(0, 1, nz)   # σ = 0 底, 1 面
    imid_x = [int(np.argmin(np.abs(zf[i] - 0.4 * H[i]))) for i in range(nx)]

    a = ax[0, 0]
    a.plot(xk, A2b, lw=1.4, ls="--", label="正压 M2", color="#7f8c8d")
    a.plot(xk, A2[np.arange(nx), imid_x], lw=2, label="总 M2", color="#2b6ea8")
    a.plot(xk, A2p[np.arange(nx), imid_x], lw=2, label="斜压 M2", color="#c0392b")
    a.axvline(xk[k], color="k", ls=":", lw=1)
    a.text(xk[k] + 3, a.get_ylim()[1] * 0.9, "Buoy1", fontsize=8)
    a.set_xlabel("x (km)"); a.set_ylabel("中层 M2 振幅 (m/s)")
    a.set_title("(a) 中层 M2 沿断面：正压 vs 总 vs 斜压", fontsize=10)
    a.legend(fontsize=8); a.grid(alpha=0.3)

    b = ax[0, 1]
    SIG = z[mwin][0] / H[:, None]          # 真实 σ 场（层厚非均匀，不能用 linspace）
    vmax = max(np.percentile(A2p, 99.5), 1e-6)
    im = b.pcolormesh(np.tile(xk[:, None], (1, nz)), SIG, A2p, shading="auto",
                      cmap="magma", vmax=vmax)
    b.axvline(xk[k], color="w", ls="--", lw=1)
    b.invert_yaxis()
    b.set_xlabel("x (km)"); b.set_ylabel("σ = z/H")
    b.set_title("(b) 斜压 M2 振幅场 (m/s)", fontsize=10)
    plt.colorbar(im, ax=b, shrink=0.85)

    c = ax[1, 0]
    c.plot(A2[k], zf[k] / 1000, lw=1.4, color="#7f8c8d", label="总 M2")
    c.plot(A2p[k], zf[k] / 1000, lw=2.2, color="#c0392b", label="斜压 M2")
    c.axvspan(0.020, 0.038, color="orange", alpha=0.25, label="实测 0.020–0.038")
    c.set_xlabel("M2 振幅 (m/s)"); c.set_ylabel("深度 (km)")
    c.set_title("(c) x=%.0f km 垂向剖面（H=%.0f m）" % (xk[k], H[k]), fontsize=10)
    c.legend(fontsize=8); c.grid(alpha=0.3)

    dd = ax[1, 1]
    dd.plot(xk, LFstd[np.arange(nx), imid_x], lw=2, color="#8e44ad", label="低频标准差 (<1/48h)")
    dd2 = dd.twinx()
    dd2.plot(xk, TR[np.arange(nx), imid_x], lw=1.4, color="#2c3e50", ls=":", label="趋势 (m/s/天)")
    dd.set_xlabel("x (km)"); dd.set_ylabel("低频标准差 (m/s)", color="#8e44ad")
    dd2.set_ylabel("线性趋势 (m/s/天)", color="#2c3e50")
    dd.set_title("(d) 低频活动与趋势的沿断面分布", fontsize=10)
    h1, l1 = dd.get_legend_handles_labels(); h2, l2 = dd2.get_legend_handles_labels()
    dd.legend(h1 + h2, l1 + l2, fontsize=7.5, loc="upper left")
    dd.grid(alpha=0.3)

    fig.suptitle("M2 正压/斜压分解（高通估计器） | %s（%s）" % (args.case, cfg["note"]), fontsize=11)
    plt.tight_layout()
    out = os.path.join(RES, "m2bc_%s.png" % cfg["tag"])
    plt.savefig(out, dpi=150, bbox_inches="tight")
    print("\n已写", out)


if __name__ == "__main__":
    main()
