# -*- coding: utf-8 -*-
"""167_error_diag.py —— 自由运行误差的结构诊断：哪里错、错成什么样、能撑多久。

只看一个总的 R² 是不够的。要让模型再往上走，必须先知道误差集中在哪：

  1. 空间分布：沿断面（深端/中段/浅端）× 垂向（表/中/底）
  2. 时间行为：空间相关随预报时长怎么掉 → 可用预报窗口有多长
  3. 误差性质：相位漂移（波形对、位置错）还是幅值衰减（位置对、幅度错）
  4. 频带：误差主要来自 M2 频段还是其他频段

用法：167_error_diag.py [--case r09] [--npz multi_lstm_r09_dmd_h6.npz]
"""
import os, argparse
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as _fm
for _p in ['/System/Library/Fonts/PingFang.ttc']:
    try: _fm.fontManager.addfont(_p)
    except Exception: pass
plt.rcParams['font.sans-serif'] = ['PingFang SC', 'Arial Unicode MS', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

HERE = os.path.dirname(os.path.abspath(__file__)); PROJ = os.path.dirname(HERE)
ML = os.path.join(PROJ, "data", "ml")
F_M2 = 1.0 / (12.42 / 24.0)


def m2_amp(u, t, f=F_M2):
    om = 2 * np.pi * f
    X = np.stack([np.cos(om * t), np.sin(om * t)], 1)
    B = np.linalg.lstsq(X, u.reshape(len(t), -1), rcond=None)[0]
    return np.hypot(B[0], B[1]).reshape(u.shape[1], u.shape[2])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", default="r09")
    ap.add_argument("--npz", default="multi_lstm_r09_dmd_h6.npz")
    args = ap.parse_args()

    d = np.load(os.path.join(ML, args.npz))
    true, fr, k, warm = d["true"], d["fr"], int(d["k"]), int(d["warm"])
    T, nx, nzs = true.shape
    s = np.load(os.path.join(ML, "schism_2dv_%s.npz" % args.case))
    t_full, x_km, H = s["t"], s["x_km"], s["H"]
    # 降采样后的时间轴
    t = t_full[warm:][:T]
    dt = t[1] - t[0]

    # ---------- 1. 空间分布 ----------
    err = np.abs(fr - true)
    mag = np.abs(true)
    x_edges = np.linspace(0, nx, 5, dtype=int)
    z_layers = [(0, nzs // 3), (nzs // 3, 2 * nzs // 3), (2 * nzs // 3, nzs)]
    print("== 误差的沿断面 × 垂向分布（相对误差，相对该格点真值 RMS）==")
    tbl = np.zeros((3, 4))
    for j, (z0, z1) in enumerate(z_layers):
        for i in range(4):
            xs0, xs1 = x_edges[i], x_edges[i + 1]
            e = err[:, xs0:xs1, z0:z1].mean()
            a = mag[:, xs0:xs1, z0:z1].mean()
            tbl[j, i] = e / max(a, 1e-9)
    print("%-8s %10s %10s %10s %10s" % ("", "深端", "中深", "中浅", "浅端"))
    for j, lab in enumerate(["表层", "中层", "底层"]):
        print("%-8s %10.2f %10.2f %10.2f %10.2f" % (lab, *tbl[j]))

    # ---------- 2. 可用预报窗口 ----------
    cor_t = np.array([np.corrcoef(fr[i].ravel(), true[i].ravel())[0, 1] for i in range(T)])
    print("\n== 预报窗口（空间相关门限）==")
    for thr in [0.9, 0.8, 0.7, 0.6, 0.5]:
        bad = np.where(cor_t[k:] < thr)[0]
        if len(bad):
            tt = (bad[0] + k) * dt
            print("  相关 > %.1f 可维持到第 %3d 帧（t = %.2f 天）" % (thr, bad[0] + k, tt))
        else:
            print("  相关 > %.1f 全程满足（%.1f 天）" % (thr, (T - k) * dt))

    # ---------- 3. 相位漂移 vs 幅值衰减 ----------
    print("\n== 误差性质：相位 vs 幅值 ==")
    iz = nzs // 2
    ix = nx // 2
    seg_list = [(k, T)]
    print("  %-10s %10s %10s" % ("时段", "最佳时移(帧)", "时移后相关"))
    for a, b in seg_list:
        sig_t = true[a:b, ix, :].mean(1)
        sig_p = fr[a:b, ix, :].mean(1)
        best = (0, -2)
        for lag in range(-6, 7):
            if lag >= 0:
                c = np.corrcoef(sig_t[lag:], sig_p[:len(sig_p) - lag])[0, 1]
            else:
                c = np.corrcoef(sig_t[:lag], sig_p[-lag:])[0, 1]
            if c > best[1]:
                best = (lag, c)
        print("  %-10s %10d %10.3f" % ("%d-%d" % (a, b), best[0], best[1]))

    # 幅值比随时间
    amp_t = m2_amp(true[k:], t[k:])
    amp_f = m2_amp(fr[k:], t[k:])
    ratio = amp_f.mean() / amp_t.mean()
    print("  M2 幅值比（全时段）%.3f；末端 1/3 时段 %.3f"
          % (ratio, m2_amp(fr[T - (T - k) // 3:], t[T - (T - k) // 3:]).mean()
             / m2_amp(true[T - (T - k) // 3:], t[T - (T - k) // 3:]).mean()))

    # ---------- 4. 频带 ----------
    print("\n== 误差的频带归属 ==")
    for f, lab in [(F_M2, "M2 (1.93 cpd)"), (2 * F_M2, "M4 (3.86 cpd)"), (0.0, "均值/低频")]:
        et = m2_amp(true[k:] - true[k:].mean(0), t[k:], f) if f > 0 else np.abs((true[k:] - true[k:].mean(0)).mean(0)).reshape(nx, nzs)
        ef = m2_amp(fr[k:] - fr[k:].mean(0), t[k:], f) if f > 0 else np.abs((fr[k:] - fr[k:].mean(0)).mean(0)).reshape(nx, nzs)
        e = m2_amp(fr[k:] - true[k:], t[k:], f) if f > 0 else np.abs((fr[k:] - true[k:]).mean(0)).reshape(nx, nzs)
        print("  %-16s 真值 %.4f  预测 %.4f  误差 %.4f" % (lab, et.mean(), ef.mean(), e.mean()))

    # ---------- 图 ----------
    fig = plt.figure(figsize=(16.5, 8.6))
    gs = fig.add_gridspec(2, 3, hspace=.34, wspace=.27)

    ax = fig.add_subplot(gs[0, 0])
    im = ax.imshow(tbl, cmap="YlOrRd", aspect="auto", vmin=0)
    ax.set_xticks(range(4)); ax.set_xticklabels(["深端", "中深", "中浅", "浅端"])
    ax.set_yticks(range(3)); ax.set_yticklabels(["表层", "中层", "底层"])
    for j in range(3):
        for i in range(4):
            ax.text(i, j, "%.2f" % tbl[j, i], ha="center", va="center", fontsize=10)
    ax.set_title("相对误差分布（沿断面 × 垂向）"); plt.colorbar(im, ax=ax, fraction=.046)

    ax = fig.add_subplot(gs[0, 1])
    ax.plot((np.arange(len(cor_t)) + warm) * (t_full[1] - t_full[0]), np.clip(cor_t, 0, 1), "b-", lw=1.8)
    for thr in [0.9, 0.8, 0.7]:
        ax.axhline(thr, color="gray", ls=":", lw=1)
    ax.set_xlabel("时间 (天)"); ax.set_ylabel("空间相关")
    ax.set_title("相关随预报时长衰减"); ax.grid(alpha=.3); ax.set_ylim(0, 1)

    ax = fig.add_subplot(gs[0, 2])
    # 滑窗 M2 幅值（整体拟合只能得到一个场，看时间演化必须开窗）
    win, times, at_s, af_s = 20, [], [], []
    for i0 in range(0, T - k - win + 1, 4):
        ts = t[k + i0:k + i0 + win]
        at_s.append(m2_amp(true[k + i0:k + i0 + win], ts)[ix, iz])
        af_s.append(m2_amp(fr[k + i0:k + i0 + win], ts)[ix, iz])
        times.append(ts.mean())
    ax.plot(times, at_s, "k-", lw=2, label="SCHISM M2")
    ax.plot(times, af_s, "r--", lw=1.5, label="预测 M2")
    ax.set_xlabel("时间 (天)"); ax.set_ylabel("M2 振幅 (m/s)")
    ax.set_title("中层中心点 M2 幅值演化"); ax.legend(fontsize=9); ax.grid(alpha=.3)

    ax = fig.add_subplot(gs[1, 0])
    A_t = m2_amp(true[k:], t[k:])
    A_f = m2_amp(fr[k:], t[k:])
    ax.scatter(A_t.ravel(), A_f.ravel(), s=6, alpha=.35, c="r")
    lim = [0, A_t.max() * 1.05]
    ax.plot(lim, lim, "k--", lw=1.1)
    ax.set_xlabel("SCHISM M2"); ax.set_ylabel("预测 M2")
    ax.set_title("M2 幅值散点  r=%.3f" % np.corrcoef(A_t.ravel(), A_f.ravel())[0, 1])
    ax.grid(alpha=.3)

    ax = fig.add_subplot(gs[1, 1])
    xs = x_km[::1]
    ax.plot(xs, A_t[:, iz], "k-", lw=2, label="SCHISM")
    ax.plot(xs, A_f[:, iz], "r--", lw=1.5, label="预测")
    ax.set_xlabel("距深端 (km)"); ax.set_ylabel("M2 振幅 (m/s)")
    ax.set_title("沿断面幅值：真值 vs 预测"); ax.legend(fontsize=9); ax.grid(alpha=.3)

    ax = fig.add_subplot(gs[1, 2])
    et_m2 = m2_amp(fr[k:] - true[k:], t[k:])
    ax.plot(xs, et_m2[:, iz], "purple", lw=1.6)
    ax.set_xlabel("距深端 (km)"); ax.set_ylabel("M2 误差振幅 (m/s)")
    ax.set_title("误差的沿断面分布"); ax.grid(alpha=.3)

    plt.suptitle("%s 自由运行误差诊断（%s）" % (args.case, args.npz), fontsize=13, y=.975)
    o = os.path.join(PROJ, "results", "error_diag_%s.png" % args.case)
    plt.savefig(o, dpi=135, bbox_inches="tight")
    print("\n已写", o)


if __name__ == "__main__":
    main()
