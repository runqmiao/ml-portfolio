# -*- coding: utf-8 -*--
"""169_amp_correct.py —— 幅值校正（统计后处理），验证"误差是幅值衰减"这个诊断。

诊断结论（167）
--------------
自由运行 90 帧后：最佳时移 = 0 帧（相位没漂），M2 幅值比 = 0.921（末端 0.883）。
也就是说波形位置对得上，只是振幅越来越小。

那么如果每 N 帧把预测的 M2 振幅重标定回参考水平，误差应该明显下降。

参考水平怎么定（不能偷看未来）
----------------------------
物理假设：内潮 M2 振幅场在数周尺度上统计平稳。
所以用**已观测的历史段**（这里取起手窗口后的前 30 帧）算 M2 振幅场 amp_ref，
之后每 STEP 帧用预测自身的滑窗振幅 amp_pred 算比值，限幅后缩放。

这等价于「数据同化」的粗糙版：定期用统计量把模式拉回观测水平。

用法：169_amp_correct.py --case r09 --npz multi_lstm_r09_dmd_h6_x.npz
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


def m2_amp(u, t):
    om = 2 * np.pi / (12.42 / 24)
    X = np.stack([np.cos(om * t), np.sin(om * t)], 1)
    B = np.linalg.lstsq(X, u.reshape(len(t), -1), rcond=None)[0]
    return np.hypot(B[0], B[1]).reshape(u.shape[1], u.shape[2])


def r2(p, q):
    return 1 - ((p - q) ** 2).sum() / ((q - q.mean()) ** 2).sum()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", default="r09")
    ap.add_argument("--npz", default="multi_lstm_r09_dmd_h6_x.npz")
    ap.add_argument("--ref", type=int, default=30, help="用起手后多少帧算参考幅值")
    ap.add_argument("--win", type=int, default=20, help="滑窗长度（帧）")
    ap.add_argument("--step", type=int, default=10, help="每多少帧校正一次")
    ap.add_argument("--clip", type=float, nargs=2, default=[0.7, 1.5], help="缩放限幅")
    args = ap.parse_args()

    d = np.load(os.path.join(ML, args.npz))
    true, fr, k, warm = d["true"], d["fr"].copy(), int(d["k"]), int(d["warm"])
    T = true.shape[0]
    s = np.load(os.path.join(ML, "schism_2dv_%s.npz" % args.case))
    t = s["t"][warm:][:T]
    dt = t[1] - t[0]
    nx, nzs = true.shape[1:]

    # 参考幅值：只用起手后前 ref 帧的真值（这些在预报时是可观测的）
    amp_ref = m2_amp(true[k:k + args.ref], t[k:k + args.ref])

    corr = fr.copy()
    log = []
    for t0 in range(k + args.ref, T - args.win, args.step):
        seg = corr[t0:t0 + args.win]
        amp_pred = m2_amp(seg, t[t0:t0 + args.win])
        ratio = np.clip(amp_ref / np.maximum(amp_pred, 1e-6), args.clip[0], args.clip[1])
        corr[t0:t0 + args.step] *= ratio[None, :, :]
        log.append((float(t[t0]), float(np.median(ratio))))

    r2_before = r2(fr[k:].ravel(), true[k:].ravel())
    r2_after = r2(corr[k:].ravel(), true[k:].ravel())
    cor_b = np.corrcoef(fr[k:].ravel(), true[k:].ravel())[0, 1]
    cor_a = np.corrcoef(corr[k:].ravel(), true[k:].ravel())[0, 1]
    rel_b = np.sqrt(((fr[k:] - true[k:]) ** 2).mean()) / np.sqrt((true[k:] ** 2).mean())
    rel_a = np.sqrt(((corr[k:] - true[k:]) ** 2).mean()) / np.sqrt((true[k:] ** 2).mean())

    print("校正前后（%s，ref=%d 帧，win=%d，step=%d，限幅 %s）"
          % (args.npz, args.ref, args.win, args.step, args.clip))
    print("%-12s %8s %8s %8s" % ("", "R²(free)", "相关", "相对误差"))
    print("%-12s %8.3f %8.3f %8.3f" % ("原始", r2_before, cor_b, rel_b))
    print("%-12s %8.3f %8.3f %8.3f" % ("幅值校正", r2_after, cor_a, rel_a))

    amp_t = m2_amp(true[k:], t[k:])
    amp_b = m2_amp(fr[k:], t[k:])
    amp_a = m2_amp(corr[k:], t[k:])
    print("\nM2 幅值比：原始 %.2f → 校正后 %.2f"
          % (amp_b.mean() / amp_t.mean(), amp_a.mean() / amp_t.mean()))

    # 分时段看是否随时间退化得好一些
    print("\n分段 R²：")
    n = T - k
    for a, b in [(0, n // 3), (n // 3, 2 * n // 3), (2 * n // 3, n)]:
        print("  第 %3d–%3d 帧：原始 %.3f → 校正 %.3f"
              % (a + k, b + k,
                 r2(fr[k + a:k + b].ravel(), true[k + a:k + b].ravel()),
                 r2(corr[k + a:k + b].ravel(), true[k + a:k + b].ravel())))

    fig = plt.figure(figsize=(16, 4.6))
    gs = fig.add_gridspec(1, 3, wspace=.25)

    ax = fig.add_subplot(gs[0])
    rel_curve = lambda p: np.sqrt(((p[k:] - true[k:]) ** 2).mean((1, 2))) / (np.sqrt((true[k:] ** 2).mean((1, 2)) + 1e-18))
    ax.plot(t[k:], rel_curve(fr), "b-", lw=1.5, label="原始")
    ax.plot(t[k:], rel_curve(corr), "r-", lw=1.5, label="幅值校正")
    ax.set_xlabel("时间 (天)"); ax.set_ylabel("相对误差")
    ax.set_title("逐帧相对误差"); ax.legend(); ax.grid(alpha=.3)

    ax = fig.add_subplot(gs[1])
    cor_curve = lambda p: np.array([np.corrcoef(p[i].ravel(), true[i].ravel())[0, 1] for i in range(k, T)])
    ax.plot(t[k:], np.clip(cor_curve(fr), 0, 1), "b-", lw=1.5, label="原始")
    ax.plot(t[k:], np.clip(cor_curve(corr), 0, 1), "r-", lw=1.5, label="幅值校正")
    ax.set_xlabel("时间 (天)"); ax.set_ylabel("空间相关")
    ax.set_title("空间结构"); ax.legend(); ax.grid(alpha=.3); ax.set_ylim(0, 1)

    ax = fig.add_subplot(gs[2])
    iz = nzs // 2
    ax.plot(s["x_km"], amp_t[:, iz], "k-", lw=2, label="SCHISM")
    ax.plot(s["x_km"], amp_b[:, iz], "b--", lw=1.3, label="原始")
    ax.plot(s["x_km"], amp_a[:, iz], "r--", lw=1.3, label="幅值校正")
    ax.set_xlabel("距深端 (km)"); ax.set_ylabel("M2 振幅 (m/s)")
    ax.set_title("沿断面 M2 幅值"); ax.legend(fontsize=8.5); ax.grid(alpha=.3)

    plt.suptitle("%s 幅值校正前后（统计后处理，非模型改进）" % args.case, fontsize=12, y=1.02)
    o = os.path.join(PROJ, "results", "amp_correct_%s.png" % args.case)
    plt.savefig(o, dpi=135, bbox_inches="tight")
    print("\n已写", o)


if __name__ == "__main__":
    main()
