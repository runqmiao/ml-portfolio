# -*- coding: utf-8 -*-
"""138_train_multisection.py —— 多断面联合：CELT 线性解 → SCHISM 非线性解。

与 135_train_r09.py 的区别：那个只用一个断面，浅端外推必崩；
这里把多个断面的 CELT/SCHISM 配对后一起训练，用「留一断面」检验泛化。

数据来源：
  SCHISM：data/ml/<case>.npz（时域 u），取 2 天后的 M2 谐波振幅
  CELT  ：../R_results/<CASE>_results.npz（u 复场），取 |u|
  约定（见 data/celt_manifest.json）：x=0 浅、x=max 深；uB=入射、uA=反射

用法：138_train_multisection.py --train r01 r08 --test r09 --epochs 4000
"""
import os, sys, glob, argparse, json
import numpy as np
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__)); PROJ = os.path.dirname(HERE)
NEW = os.path.dirname(PROJ)
OM = 1.405189028e-04

PAIRS = {   # data/ml 名 → (R_results 名, 帧间隔小时)
    "schism_2dv_r01": ("R01_results.npz", 1.5),
    "schism_2dv_r08": ("R08_results.npz", 1.5),
    "schism_2dv_r09": ("R09_celtpy_results.npz", 1.5),
    # r09 地形变体：地形不同 → 2026-12-11 起各自跑独立 CELT（原先是借 r09 的按水深取）
    "schism_2dv_v1": ("V1_celtpy_results.npz", 1.5),
    "schism_2dv_v3": ("V3_celtpy_results.npz", 1.5),
    "schism_2dv_v4": ("V4_celtpy_results.npz", 1.5),
    "schism_2dv_v5": ("V5_celtpy_results.npz", 1.5),
    "schism_2dv_v6": ("R09_celtpy_results.npz", 1.5),  # v6 未跑独立 CELT，暂借 r09
}

# 这些算例用「按水深匹配」而不是「按 x 匹配」
# 2026-12-11：变体已有独立 CELT 解（同坐标系），改为按 x 匹配，故此处留空
BY_H = set()


def schism_m2(case):
    """从时域 u 算 M2 振幅，返回 (amp(nx,nz), x_km, H, z_layer(nx,nz))。"""
    d = np.load(os.path.join(PROJ, "data", "ml", case + ".npz"))
    u, t, x_km, H = d["u"].astype("f8"), d["t"], d["x_km"], d["H"]
    z = d["z"].astype("f8")            # 层界面距底高度 (T, nx, nz)
    nx, nz = u.shape[1], u.shape[2]

    # 去掉水平平均（正压），只留斜压
    ubc = u - u.mean(axis=1, keepdims=True)

    sel = t >= 2.0
    tt = t[sel] * 86400.0
    uu = ubc[sel]
    # 最小二乘 M2 拟合
    c, s = np.cos(OM * tt), np.sin(OM * tt)
    A = (uu * c[:, None, None]).sum(0) * 2.0 / sel.sum()
    B = (uu * s[:, None, None]).sum(0) * 2.0 / sel.sum()
    amp = np.hypot(A, B)
    # 层中心深度（距水面），只取一帧的层坐标
    # 现有算例的 z 是负的 z 坐标（-H→0），新导出的 R09 是正的距底高度（0→H），两者都兼容
    z0 = z[0]
    if np.nanmean(z0[:, 0]) > 0:          # 距底高度
        zc = 0.5 * (z0 + np.concatenate([z0[:, :1] * 0, z0[:, :-1]], 1))
        depth = H[:, None] - zc
    else:                                  # z 坐标（负）
        zc = 0.5 * (z0 + np.concatenate([z0[:, :1], z0[:, :-1]], 1))
        depth = -zc
    return amp, x_km, H, depth


def celt_field(path, x_km, H, depth, by_h=False):
    """把 CELT 的 |u| 插到 SCHISM 的 (x, depth) 网格上。

    方向：CELT 的 x=0 是浅端（H_profile 递增），SCHISM 的 x=0 是深端，
    必须先把 CELT 镜像到「x=0 深」。by_h=True 时按局地水深匹配
    （用于只改地形的变体，没有各自的 CELT 解）。
    """
    d = np.load(path)
    u = np.abs(d["u"]); xu = d["X_km"]; Hu = d["H_profile"]; zu = d["z_out"]
    if Hu[0] < Hu[-1]:                     # CELT x=0 浅 → 镜像成 x=0 深
        xu = xu[-1] + xu[0] - xu
        Hu = Hu[::-1]
        u = u[:, ::-1]
    nx, nz = depth.shape
    out = np.full((nx, nz), np.nan)
    for i in range(nx):
        jc = int(np.argmin(np.abs(Hu - H[i]))) if by_h else int(np.argmin(np.abs(xu - x_km[i])))
        zv = zu <= Hu[jc]
        val = depth[i] <= H[i]
        out[i, val] = np.interp(depth[i][val], zu[zv], u[jc, zv])
    return np.where(depth <= H[:, None], out, np.nan)


def n2_field(path, x_km, H, depth):
    d = np.load(path); N2, zc = d["N2_interpolated_values"], d["z_out"]
    if d["H_profile"][0] < d["H_profile"][-1]:
        N2 = N2[:, ::-1]                   # CELT x=0 浅 → 镜像成 x=0 深
    nx, nz = depth.shape
    out = np.zeros((nx, nz), "f4")
    for i in range(nx):
        j = int(np.clip(round(i / (nx - 1) * (N2.shape[1] - 1)), 0, N2.shape[1] - 1))
        out[i] = np.interp(depth[i], zc, N2[:, j])
    return np.clip(out, 1e-8, None)


def build(cases, tag_id, norm=False):
    X, Y, C, meta = [], [], [], []
    for ci, case in enumerate(cases):
        celt_name = PAIRS[case][0]
        celt_path = os.path.join(NEW, "R_results", celt_name)
        amp, x_km, H, depth = schism_m2(case)
        cel = celt_field(celt_path, x_km, H, depth, by_h=(case in BY_H))
        n2 = n2_field(celt_path, x_km, H, depth)
        nx, nz = amp.shape
        # 按断面强度归一化，消除不同断面强迫振幅带来的量级差
        sc = float(np.nanpercentile(np.abs(amp), 95)) if norm else 1.0
        feats_scale = sc

        k = 5
        Hs = np.convolve(H, np.ones(2 * k + 1) / (2 * k + 1), mode="same")
        Hs[:k] = H[:k]; Hs[-k:] = H[-k:]
        slp = np.degrees(np.arctan(-np.gradient(Hs, x_km * 1000)))

        zH = depth / H[:, None]
        Xc = np.repeat(x_km[:, None], nz, 1)
        Hc = np.repeat(H[:, None], nz, 1)
        Sc = np.repeat(slp[:, None], nz, 1)
        feats = np.stack([Xc, Hc / 1000, zH, Sc, np.log10(n2) + 6, cel / feats_scale], -1)
        m = np.isfinite(feats).all(-1) & np.isfinite(amp)
        X.append(feats[m]); Y.append((amp / feats_scale)[m]); C.append(np.zeros(m.sum()) + ci)
        meta.append(dict(case=case, nx=nx, nz=nz, n=int(m.sum()), celt=celt_name, scale=feats_scale))
        print("  %-18s nx=%3d nz=%2d 样本 %5d  H %.0f→%.0f  |u|max %.2f  尺度 %.3f"
              % (case, nx, nz, m.sum(), H[0], H[-1], np.nanmax(amp), feats_scale))
    return (np.concatenate(X).astype("f4"), np.concatenate(Y).astype("f4"),
            np.concatenate(C).astype("f4"), meta)


class MLP(nn.Module):
    def __init__(self, nin, w=192, d=5):
        super().__init__()
        L, last = [], nin
        for _ in range(d):
            L += [nn.Linear(last, w), nn.SiLU()]
            last = w
        L += [nn.Linear(last, 1)]
        self.net = nn.Sequential(*L)
    def forward(self, x): return self.net(x).squeeze(-1)


def run(Xtr, Ytr, Xte, Yte, epochs, seed, dev):
    torch.manual_seed(seed)
    net = MLP(Xtr.shape[1]).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-5)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=epochs)
    a = torch.tensor(Xtr, device=dev); b = torch.tensor(Ytr, device=dev)
    best, bstate = 1e9, None
    for ep in range(epochs):
        net.train(); opt.zero_grad()
        p = net(a)
        w = 1.0 / (b.abs() + 0.05)
        loss = (w * (p - b) ** 2).mean()
        loss.backward(); opt.step(); sch.step()
        if ep % 50 == 0 or ep == epochs - 1:
            net.eval()
            with torch.no_grad():
                v = ((net(a) - b) ** 2).mean().item()
            if v < best: best, bstate = v, {k: t.clone() for k, t in net.state_dict().items()}
    net.load_state_dict(bstate); net.eval()
    with torch.no_grad():
        return net, net(torch.tensor(Xte, device=dev)).cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", nargs="+", default=["schism_2dv_r01", "schism_2dv_r08"])
    ap.add_argument("--test", default="schism_2dv_r09")
    ap.add_argument("--epochs", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="m3")
    ap.add_argument("--norm", action="store_true", help="按断面 P95 归一化，消除强迫振幅量级差")
    args = ap.parse_args()
    dev = "mps" if torch.backends.mps.is_available() else "cpu"

    print("训练断面：")
    Xtr, Ytr, _, _ = build(args.train, 0, args.norm)
    print("测试断面：")
    Xte, Yte, cte, meta = build([args.test], len(args.train), args.norm)

    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-8
    net, pred = run((Xtr - mu) / sd, Ytr, (Xte - mu) / sd, Yte, args.epochs, args.seed, dev)

    def rep(m, nm):
        y, p, c = Yte[m], pred[m], Xte[m][:, 5]
        rn = np.abs(p - y) / np.maximum(np.abs(y), 1e-3)
        rc = np.abs(c - y) / np.maximum(np.abs(y), 1e-3)
        print("  %-10s n=%5d  RMSE %.4f  R2 %7.3f  |相对|中位 网络 %.2f / CELT %.2f"
              % (nm, m.sum(), np.sqrt(((p - y) ** 2).mean()),
                 1 - ((p - y) ** 2).sum() / ((y - y.mean()) ** 2).sum(),
                 np.median(rn), np.median(rc)))

    print("\n测试断面各项：")
    np.savez(os.path.join(PROJ, "data", "ml", "train_multisection_%s.npz" % args.tag),
             y=Yte, pred=pred, cel=Xte[:, 5], x=Xte[:, 0], zH=Xte[:, 2],
             H=Xte[:, 1], slope=Xte[:, 3],
             train=np.array(args.train), test=args.test, scale=meta[-1]["scale"])
    print("  预测已存 data/ml/train_multisection_%s.npz" % args.tag)

    rep(np.ones(len(Yte), bool), "全断面")
    # 按 x 分 4 段
    xs_all = Xte[:, 0]
    L = xs_all.max()
    for a, b, nm in [(0, .25 * L, "深端"), (.25 * L, .6 * L, "中段"),
                     (.6 * L, .8 * L, "坡折"), (.8 * L, L + 1, "浅端")]:
        rep((xs_all >= a) & (xs_all < b), nm)


if __name__ == "__main__":
    main()
