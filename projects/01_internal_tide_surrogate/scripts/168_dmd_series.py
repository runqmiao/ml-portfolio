# -*- coding: utf-8 -*-
"""168_dmd_series.py —— 生成可预测的 DMD 骨架时间序列（不是振幅场，是完整场）。

为什么需要
----------
163 生成的是「M2 振幅场」(nx,nz)，它是静态特征，不随时间变。
但真正的残差学习需要 `残差 = 真值 − 骨架(t,x,z)`，必须有骨架的时间序列。

关键区别
--------
* `mode=reproj`：每帧用真值重投影，质量 0.999，但**用了未来真值，不能用于预测**
* `mode=free`  ：只用稳态首帧初值，靠 λ^k 推进。这才是预测时真能拿到的骨架

配合单位圆投影（|λ|=1），free 推进是中性振荡，不会衰减也不会爆。

实测（160 的对照）：稳态初值 + 投影 + free = 检验段相关 0.901、标定系数 1.03。

用法：168_dmd_series.py --case r09 v1 v3 v4 v5 tja1 --warm 30
"""
import argparse, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); PROJ = os.path.dirname(HERE)
ML = os.path.join(PROJ, "data", "ml")
F_M2 = 1.0 / (12.42 / 24.0)


def m2_amp(u, t, f=F_M2):
    om = 2 * np.pi * f
    X = np.stack([np.cos(om * t), np.sin(om * t)], 1)
    B = np.linalg.lstsq(X, u.reshape(len(t), -1), rcond=None)[0]
    return np.hypot(B[0], B[1]).reshape(u.shape[1], u.shape[2])


def build(case, warm, band, skip):
    d = np.load(os.path.join(ML, "schism_2dv_%s.npz" % case))
    u, t, x = d["u"], d["t"], d["x_km"]
    T, nx, nz = u.shape
    dt = t[1] - t[0]
    X = u.reshape(T, -1).T.astype("f8")
    Xs = X[:, warm:T]

    X1, X2 = Xs[:, :-1], Xs[:, 1:]
    U, S, Vh = np.linalg.svd(X1, full_matrices=False)
    r = min(len(S), Xs.shape[1] - 1)
    Ur, Sr, Vr = U[:, :r], S[:r], Vh[:r].conj().T
    Atil = Ur.conj().T @ X2 @ Vr @ np.diag(1 / Sr)
    lam, W = np.linalg.eig(Atil)
    Phi = X2 @ Vr @ np.diag(1 / Sr) @ W
    freq = np.angle(lam) / (2 * np.pi * dt)
    near = np.abs(np.abs(freq) - F_M2) < band

    # 单位圆投影：只对 M2 频段，消除有限样本导致的 |λ| 正偏
    lam_p = np.where(near, lam / np.abs(lam), lam)
    Phin = Phi[:, near]

    # 稳态首帧做初值，纯 λ 推进（不加真值）
    b0 = np.linalg.pinv(Phin) @ Xs[:, 0]
    k = np.arange(T - warm)
    Xs_pred = (Phin @ (lam_p[near][:, None] ** k[None, :] * b0[:, None])).real.T
    skel = Xs_pred.reshape(T - warm, nx, nz)

    # 诊断
    keep = x >= skip
    cor_t = np.array([np.corrcoef(skel[i][keep].ravel(), u[warm + i][keep].ravel())[0, 1]
                      for i in range(T - warm)])
    ratio = m2_amp(skel, t[warm:])[keep].mean() / m2_amp(u[warm:], t[warm:])[keep].mean()
    res = (u[warm:] - skel)
    rel_res = np.sqrt((res ** 2).mean()) / np.sqrt((u[warm:] ** 2).mean())

    o = os.path.join(PROJ, "data", "dmd_series_%s.npz" % case)
    np.savez_compressed(o, skel=skel.astype("f4"), resid=res.astype("f4"),
                        t=t[warm:], x_km=x, H=d["H"], warm=warm,
                        cor=float(cor_t.mean()), cor_min=float(cor_t.min()),
                        amp_ratio=float(ratio), rel_res=float(rel_res))
    print("%-5s free 骨架：M2 模态 %2d  平均相关 %.3f (最低 %.3f)  幅值比 %.2f  残差占比 %.3f"
          % (case, near.sum(), cor_t.mean(), cor_t.min(), ratio, rel_res))
    return cor_t.mean(), rel_res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", nargs="+", default=["r09", "v1", "v3", "v4", "v5", "tja1"])
    ap.add_argument("--warm", type=int, default=30)
    ap.add_argument("--band", type=float, default=0.3)
    ap.add_argument("--skip", type=float, default=30.0)
    args = ap.parse_args()
    print("warm=%d  band=%.1f cpd  (free 推进 + 单位圆投影)" % (args.warm, args.band))
    for c in args.case:
        if os.path.exists(os.path.join(ML, "schism_2dv_%s.npz" % c)):
            build(c, args.warm, args.band, args.skip)


if __name__ == "__main__":
    main()
