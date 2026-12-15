# -*- coding: utf-8 -*-
"""163_dmd_skeleton.py —— 为每个断面生成 DMD-M2 线性骨架（替代 CELT 解析解）。

为什么需要
----------
147 的 static 特征第 6 维是 CELT 解析解算出的 M2 振幅场。但 docs/06 第 9.4 节已证伪：
CELT 在 TJA1 上空间相关只有 0.073、形状与真值相反（浅端单调衰减 vs 真值平坦）。
消融也显示去掉 CELT 后 R² 反而略升（0.805 → 0.816）——它在提供反向偏置。

而 DMD-M2 在同一断面能做到 0.916（时间留出、重投影模式）。所以把骨架换掉。

口径（关键，见 docs/06 第 9.7 节）
------------------------------
* 丢掉前 `--warm` 帧（默认 30，即 t<1.9 天的 spin-up），只用稳态段估算子
* 对 M2 频段模态做**单位圆投影** |λ|→1，消除有限样本导致的模长正偏
* 骨架振幅用 reproj 模式（每帧用真值重投影，算子本身不含未来信息）
  这样得到的是「这段观测里最干净的 M2 线性成分」，作为 static 特征用途正当

用法：
  163_dmd_skeleton.py --case r09                 # 单个
  163_dmd_skeleton.py --case r09 v1 v3 v4 v5 tja1 # 批量
"""
import argparse, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); PROJ = os.path.dirname(HERE)
F_M2 = 1.0 / (12.42 / 24.0)


def m2_amp(u, t):
    om = 2 * np.pi / (12.42 / 24)
    X = np.stack([np.cos(om * t), np.sin(om * t)], 1)
    B = np.linalg.lstsq(X, u.reshape(len(t), -1), rcond=None)[0]
    return np.hypot(B[0], B[1]).reshape(u.shape[1], u.shape[2])


def build(case, warm, skip, rank, band, project, mode):
    f = os.path.join(PROJ, "data", "ml", "schism_2dv_%s.npz" % case)
    d = np.load(f)
    u, t, x, H = d["u"], d["t"], d["x_km"], d["H"]
    T, nx, nz = u.shape
    dt = t[1] - t[0]
    X = u.reshape(T, -1).T.astype("f8")

    # 只用稳态段估算子
    Xs = X[:, warm:T]
    X1, X2 = Xs[:, 0:-1], Xs[:, 1:]
    U, S, Vh = np.linalg.svd(X1, full_matrices=False)
    r = min(rank, len(S))
    Ur, Sr, Vr = U[:, :r], S[:r], Vh[:r].conj().T
    Atil = Ur.conj().T @ X2 @ Vr @ np.diag(1 / Sr)
    lam, W = np.linalg.eig(Atil)
    Phi = X2 @ Vr @ np.diag(1 / Sr) @ W
    freq = np.angle(lam) / (2 * np.pi * dt)
    near = np.abs(np.abs(freq) - F_M2) < band
    if project:
        lam = np.where(near, lam / np.abs(lam), lam)
        Atil = W @ np.diag(lam) @ np.linalg.inv(W)

    # 重建稳态段
    Phin = Phi[:, near]
    if mode == "reproj":
        # 每帧用真值重投影：X_t = Phi * (pinv(Phi) X_t)
        B = np.linalg.pinv(Phin) @ Xs
        Xr = Phin @ B
    else:  # free：只用首帧初值
        b0 = np.linalg.pinv(Phin) @ Xs[:, 0]
        k = np.arange(len(t) - warm)
        Xr = Phin @ (lam[near][:, None] ** k[None, :] * b0[:, None])
    Xr = Xr.real.T.reshape(len(t) - warm, nx, nz)

    amp = m2_amp(Xr, t[warm:])
    tru = m2_amp(u[warm:], t[warm:])
    keep = x >= skip
    rr = np.corrcoef(tru[keep].ravel(), amp[keep].ravel())[0, 1]
    st = (tru[keep] * amp[keep]).sum() / (amp[keep] ** 2).sum()

    o = os.path.join(PROJ, "data", "dmd_skel_%s.npz" % case)
    np.savez_compressed(o, amp=amp, x_km=x, H=H, t0=t[warm], dt=dt,
                        lam=np.abs(lam), freq=freq, near=near,
                        cor=rr, scale=st, warm=warm, mode=mode, project=project)
    print("%-6s 骨架 %s %s  M2 模态 %2d  |λ|中位 %.4f  相关 %.3f  标定 %.2f  → %s"
          % (case, mode, "投影" if project else "原始", near.sum(),
             np.median(np.abs(lam)), rr, st, os.path.basename(o)))
    return rr, st


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", nargs="+", default=["r09"])
    ap.add_argument("--warm", type=int, default=30)
    ap.add_argument("--skip", type=float, default=30.0)
    ap.add_argument("--rank", type=int, default=0, help="0=自动取稳态段帧数-1")
    ap.add_argument("--band", type=float, default=0.3)
    ap.add_argument("--no_project", action="store_true")
    ap.add_argument("--mode", choices=["reproj", "free"], default="reproj")
    args = ap.parse_args()

    print("warm=%d  mode=%s  project=%s" % (args.warm, args.mode, not args.no_project))
    for c in args.case:
        d = np.load(os.path.join(PROJ, "data", "ml", "schism_2dv_%s.npz" % c))
        T = d["u"].shape[0]
        rk = args.rank if args.rank > 0 else max(5, (T - args.warm) - 1)
        build(c, args.warm, args.skip, min(rk, 200), args.band, not args.no_project, args.mode)


if __name__ == "__main__":
    main()
