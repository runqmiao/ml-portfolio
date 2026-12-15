# -*- coding: utf-8 -*-
"""173_waveparam_data.py —— 谐波参数化的数据底：真值的 M2/M4 复振幅场。

换架构的第一步，先回答一个问题
------------------------------
新架构打算不再逐帧自回归，而是「预测 M2/M4 的复振幅场 A(x,z)、φ(x,z)，
再由 u(x,z,t)=Σ_k A_k cos(kωt+φ_k) 给出任意时刻」。

这能不能成立，取决于一个上限：**只用 M2+M4 两阶谐波重建真值，R² 有多高？**
如果这个上限只有 0.8，那新架构天花板就在 0.8，不如现在的 0.777 多少——不值得做。
如果上限 0.95+，说明谐波表示本身够用，瓶颈确实在「学空间分布」，那就该做。

同时输出每个断面的 A2/A4/φ2/φ4 场，供后续训练使用。

与旧代码的隔离
--------------
本脚本只新建文件，不读取也不覆盖任何旧 npz：
  新数据 -> data/wp/wp_<case>.npz
  读数只用已有的 data/ml/schism_2dv_<case>.npz（只读）

用法：173_waveparam_data.py --case r09 v1 v3 v4 v5 tja1
"""
import os, argparse
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); PROJ = os.path.dirname(HERE)
ML = os.path.join(PROJ, "data", "ml")
WP = os.path.join(PROJ, "data", "wp")
OM2 = 2 * np.pi / (12.42 / 24)


def fit_harmonics(u, t, nharm=2, demean=True):
    """逐格点最小二乘拟合 k=1..nharm 的 cos/sin（即 M2、M4）。返回 B(2nharm+1, npos)。"""
    cols = []
    for k in range(1, nharm + 1):
        cols.append(np.cos(k * OM2 * t))
        cols.append(np.sin(k * OM2 * t))
    if demean:
        cols.append(np.ones_like(t))
    X = np.stack(cols, 1)
    return np.linalg.lstsq(X, u.reshape(len(t), -1), rcond=None)[0], X


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", nargs="+", default=["r09", "v1", "v3", "v4", "v5", "tja1"])
    ap.add_argument("--warm", type=int, default=30)
    ap.add_argument("--nharm", type=int, default=2, help="2 = M2 + M4；3 = 再加 M6")
    args = ap.parse_args()
    os.makedirs(WP, exist_ok=True)

    print("谐波重建上限（用真值自身的 M2+M4 重建，衡量这种表示的表达能力）")
    print("%-6s %8s %9s %9s %9s" % ("case", "R²(重建)", "M2占比", "M4占比", "残差占比"))
    for c in args.case:
        p = os.path.join(ML, "schism_2dv_%s.npz" % c)
        if not os.path.exists(p):
            print("  %s 缺数据" % c); continue
        d = np.load(p)
        u, t, xk, H = d["u"], d["t"], d["x_km"], d["H"]   # 原始带符号 u，绝不能取 abs
        w = args.warm
        u_, t_ = u[w:], t[w:]
        T, nx, nz = u_.shape

        B, X = fit_harmonics(u_, t_, args.nharm)
        recon = (X @ B).reshape(T, nx, nz)
        res = u_ - recon
        r2 = 1 - (res ** 2).sum() / ((u_ - u_.mean()) ** 2).sum()

        e_tot = (u_ ** 2).sum()
        e_h = {}
        for k in range(1, args.nharm + 1):
            # 第 k 阶：(2k-2, 2k-1) 两列对应的 cos/sin
            A = np.hypot(B[2 * k - 2], B[2 * k - 1])
            e_h[k] = ((A ** 2) * (T / 2)).sum() / e_tot
        print("%-6s %8.3f %8.1f%% %8.1f%% %8.1f%%"
              % (c, r2, 100 * e_h.get(1, 0), 100 * e_h.get(2, 0), 100 * (1 - sum(e_h.values()))))

        # 导出复振幅场（幅度 + 相位，单位：归一化前的 m/s）
        z = d["z"] if "z" in d.files else None
        out = {"x_km": xk, "H": H, "t": t_, "u": u_.astype("f4"),
               "recon": recon.astype("f4"), "r2_recon": r2, "warm": w}
        for k in range(1, args.nharm + 1):
            re, im = B[2 * k - 2], B[2 * k - 1]
            out["A%d" % (2 * k)] = np.hypot(re, im).reshape(nx, nz).astype("f4")
            out["phi%d" % (2 * k)] = np.arctan2(-im, re).reshape(nx, nz).astype("f4")
        if z is not None:
            out["z"] = z
        np.savez_compressed(os.path.join(WP, "wp_%s.npz" % c), **out)
        print("      -> data/wp/wp_%s.npz" % c)


if __name__ == "__main__":
    main()
