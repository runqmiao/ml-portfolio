# -*- coding: utf-8 -*-
"""135_train_r09.py —— R09 断面：CELT 线性解 → SCHISM 非线性解 的残差学习。

与 91_train_surrogate.py（超分任务）不同，这里是**同一网格上的物理校正**：
输入 CELT 的线性振幅 + 位置/地形/层结特征，输出 SCHISM 的 M2 振幅。

数据：
  data/r09_align.npz  sch/cel/xs/Hs/zs   (203,60)
  data/r09_8d.npz     ts/vs/xs/Hs        8 天时域场，用于算 N2

划分（关键）：按 x 分段，前 160 km 训练、后 42 km 测试，检验空间外推能力。
             另做随机划分作对照，看「见过该处地形」能带来多少提升。

用法：135_train_r09.py [--epochs 3000] [--tag base]
"""
import os, sys, argparse, json, time
import numpy as np

import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__)); PROJ = os.path.dirname(HERE)

# ---------------------------------------------------------------- 数据
def load():
    da = np.load(os.path.join(PROJ, "data", "r09_align.npz"))
    sch, cel, xs, Hs, zs = da["sch"], da["cel"], da["xs"], da["Hs"], da["zs"]
    nx, nz = sch.shape

    # N2：从 8 天时域场的 M2 相位无关性看不出层结，直接用 ts.ic 反推
    # 这里用 CELT 结果里存的原始 N2，重采样到 SCHISM 的 sigma 层
    dc = np.load(os.path.join(PROJ, "..", "R_results", "R09_results.npz"))
    N2c, zc = dc["N2_interpolated_values"], dc["z_out"]
    N2 = np.zeros((nx, nz), dtype="f4")
    for i in range(nx):
        depth = np.abs(zs[i])
        N2[i] = np.interp(depth, zc, N2c[:, min(1022, int(i / (nx - 1) * 1022))])
    N2 = np.clip(N2, 1e-8, None)

    # 坡度：5 km 窗口平滑后差分（逐点差分噪声太大）
    k = 5
    Hs_s = np.convolve(Hs, np.ones(2 * k + 1) / (2 * k + 1), mode="same")
    Hs_s[:k] = Hs[:k]; Hs_s[-k:] = Hs[-k:]
    slp = -np.gradient(Hs_s, xs * 1000.0)
    slp_deg = np.degrees(np.arctan(slp))

    return dict(sch=sch, cel=cel, xs=xs, Hs=Hs, zs=zs, N2=N2,
                slope=slp_deg, nx=nx, nz=nz)


def build_xy(d):
    """展平成样本矩阵。"""
    xs, Hs, zs = d["xs"], d["Hs"], d["zs"]
    nx, nz = d["nx"], d["nz"]

    X_km = np.repeat(xs[:, None], nz, 1)
    H = np.repeat(Hs[:, None], nz, 1)
    zH = np.abs(zs) / Hs[:, None]
    SL = np.repeat(d["slope"][:, None], nz, 1)
    N2 = d["N2"]
    CEL = d["cel"]
    Y = d["sch"]

    m = np.isfinite(CEL) & np.isfinite(Y) & np.isfinite(N2)

    # 标准化用的统计量（只用训练段，见 split）
    feats = [X_km, H / 1000.0, zH, SL, np.log10(N2) + 6.0, CEL]
    names = ["x_km", "H_km", "z/H", "slope_deg", "log10N2+6", "u_celt"]
    A = np.stack([f[m] for f in feats], 1).astype("f4")
    yy = Y[m].astype("f4")
    ii, jj = np.where(m)
    return A, yy, ii, jj, names


class MLP(nn.Module):
    def __init__(self, nin, width=128, depth=4):
        super().__init__()
        layers, last = [], nin
        for _ in range(depth):
            layers += [nn.Linear(last, width), nn.SiLU()]
            last = width
        layers += [nn.Linear(last, 1)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(-1)


def train_one(Atr, ytr, Ava, yva, epochs=3000, width=128, depth=4, seed=0, lr=2e-3):
    torch.manual_seed(seed); np.random.seed(seed)
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    net = MLP(Atr.shape[1], width, depth).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    Xtr = torch.tensor(Atr, device=dev); Ytr = torch.tensor(ytr, device=dev)
    Xva = torch.tensor(Ava, device=dev); Yva = torch.tensor(yva, device=dev)
    best, best_state = 1e9, None
    for ep in range(epochs):
        net.train(); opt.zero_grad()
        pred = net(Xtr)
        # 相对误差加权：小振幅处不主导损失
        w = 1.0 / (Ytr.abs() + 0.05)
        loss = (w * (pred - Ytr) ** 2).mean()
        loss.backward(); opt.step(); sch.step()
        if ep % 20 == 0 or ep == epochs - 1:
            net.eval()
            with torch.no_grad():
                pv = net(Xva)
                vloss = ((pv - Yva) ** 2).mean().item()
            if vloss < best:
                best, best_state = vloss, {k: v.clone() for k, v in net.state_dict().items()}
    net.load_state_dict(best_state)
    return net, dev, best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=3000)
    ap.add_argument("--width", type=int, default=128)
    ap.add_argument("--depth", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="base")
    ap.add_argument("--split", default="x", choices=["x", "random"])
    args = ap.parse_args()

    d = load()
    A, y, ii, jj, names = build_xy(d)
    xs = d["xs"]
    print("样本 %d  特征 %d  断面 %d×%d" % (len(A), A.shape[1], d["nx"], d["nz"]))

    # 划分
    if args.split == "x":
        tr = xs[ii] <= 160.0
        te = ~tr
        print("按 x 划分：训练 <=160 km (%d) 测试 >160 km (%d)" % (tr.sum(), te.sum()))
    else:
        rng = np.random.default_rng(0)
        idx = rng.permutation(len(A))
        cut = int(0.8 * len(A))
        tr = np.zeros(len(A), bool); tr[idx[:cut]] = True
        te = ~tr
        print("随机划分：训练 %d 测试 %d" % (tr.sum(), te.sum()))

    mu, sd = A[tr].mean(0), A[tr].std(0) + 1e-8
    Atr = (A[tr] - mu) / sd; ytr = y[tr]
    # 验证集：训练段内按时间无关的间隔抽 10%
    rng = np.random.default_rng(1)
    ii2 = rng.permutation(len(Atr)); nv = int(0.1 * len(Atr))
    va = ii2[:nv]; trn = ii2[nv:]
    t0 = time.time()
    net, dev, vloss = train_one(Atr[trn], ytr[trn], Atr[va], ytr[va],
                                args.epochs, args.width, args.depth, args.seed)
    print("训练 %.1f s  验证 MSE %.5f" % (time.time() - t0, vloss))

    # 评估
    with torch.no_grad():
        p_all = net(torch.tensor((A - mu) / sd, device=dev, dtype=torch.float32)).cpu().numpy()

    iCELT = names.index("u_celt")

    def metrics(mask, nm):
        yy, pp = y[mask], p_all[mask]
        cc = A[mask][:, iCELT]   # CELT 基线（仅取有效样本位置）
        rel = np.abs(pp - yy) / np.maximum(np.abs(yy), 1e-3)
        base = np.abs(cc - yy) / np.maximum(np.abs(yy), 1e-3)
        print("  %-8s n=%5d  RMSE %.4f  R2 %.3f  |相对误差|中位 网络 %.2f / CELT %.2f"
              % (nm, mask.sum(), np.sqrt(((pp - yy) ** 2).mean()),
                 1 - ((pp - yy) ** 2).sum() / ((yy - yy.mean()) ** 2).sum(),
                 np.median(rel), np.median(base)))
        return pp

    print("\n评估：")
    metrics(tr, "训练段")
    metrics(te, "测试段")
    print()

    # 重建到全场
    pred = np.full((d["nx"], d["nz"]), np.nan, dtype="f4")
    pred[ii, jj] = p_all
    np.savez(os.path.join(PROJ, "data", "r09_pred_%s.npz" % args.tag),
             pred=pred, sch=d["sch"], cel=d["cel"], xs=xs, Hs=d["Hs"], zs=d["zs"])

    # 出图
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    matplotlib.rcParams["font.sans-serif"] = ["PingFang SC", "Arial Unicode MS"]
    matplotlib.rcParams["axes.unicode_minus"] = False
    fig, axs = plt.subplots(2, 3, figsize=(17, 8.5))
    panels = [(d["cel"], "CELT 线性解"), (d["sch"], "SCHISM 真值"), (pred, "网络预测")]
    vmax = np.nanpercentile(np.abs(d["sch"]), 99)
    for ax, (dat, tt) in zip(axs[0], panels):
        pm = ax.pcolormesh(np.repeat(xs[:, None], d["nz"], 1), d["zs"], dat, vmin=0, vmax=vmax,
                           cmap="turbo", shading="auto")
        ax.plot(xs, -d["Hs"], "k-", lw=1.1); ax.fill_between(xs, -d["Hs"], -3700, color="0.3")
        ax.set_ylim(-3700, 0); ax.set_xlabel("距离 (km) 0=深端"); ax.set_ylabel("水深 (m)")
        ax.set_title(tt, fontsize=10); plt.colorbar(pm, ax=ax, fraction=.045, label="m/s")
        if ax is axs[0][2]:
            ax.axvline(160, color="w", ls="--", lw=1.5)
    ax = axs[1][0]
    ax.pcolormesh(np.repeat(xs[:, None], d["nz"], 1), d["zs"], pred - d["sch"],
                  vmin=-vmax/3, vmax=vmax/3, cmap="RdBu_r", shading="auto")
    ax.plot(xs, -d["Hs"], "k-", lw=1.1); ax.fill_between(xs, -d["Hs"], -3700, color="0.3")
    ax.set_ylim(-3700, 0); ax.set_xlabel("距离 (km)"); ax.set_ylabel("水深 (m)")
    ax.set_title("网络 − SCHISM", fontsize=10)
    ax = axs[1][1]
    for dat, lb, cc in [(d["cel"], "CELT", "#2980b9"), (pred, "网络", "#e67e22")]:
        prof = np.array([np.nanmax(dat[max(0, i-3):i+4], axis=0).max() if False else np.nanmax(dat[i]) for i in range(d["nx"])])
        ax.plot(xs, prof, label=lb, color=cc, lw=1.4)
    ax.plot(xs, np.nanmax(d["sch"], 1), "k-", lw=1.6, label="SCHISM")
    ax.axvspan(160, 202, color="yellow", alpha=.15, label="测试段")
    ax.set_xlabel("距离 (km)"); ax.set_ylabel("垂向最大振幅 (m/s)"); ax.legend(fontsize=8); ax.grid(alpha=.2)
    ax.set_title("沿断面振幅", fontsize=10)
    ax = axs[1][2]
    for dat, lb, cc in [(d["cel"], "CELT", "#2980b9"), (pred, "网络", "#e67e22")]:
        r = (dat - d["sch"]) / np.maximum(np.abs(d["sch"]), 1e-3)
        ax.hist(np.nanmedian(np.abs(r), 1), bins=25, alpha=.55, label=lb, color=cc)
    ax.set_xlabel("逐点相对误差中位（每列）"); ax.set_ylabel("列数"); ax.legend(fontsize=8)
    ax.set_title("误差分布", fontsize=10)
    plt.tight_layout()
    out = os.path.join(PROJ, "results", "r09_nn_%s.png" % args.tag)
    plt.savefig(out, dpi=150, bbox_inches="tight")
    print("图已存", out)


if __name__ == "__main__":
    main()
