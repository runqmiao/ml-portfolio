# -*- coding: utf-8 -*-
"""17_pinn_residual.py —— 在 r01 单算例上做「物理约束残差网络」最小对照。

三组，同数据 / 同骨干 / 同种子 / 同轮数，只改约束形式：

  A  data : pred = 粗场上采样 + UNet(7ch)          —— 纯数据，复刻 91 的配方
  B  psi  : pred = 粗场 + u_corr(ψ)，∫u_corr dz = 0 —— 流函数硬约束（λ=0）
  C  pinn : B + λ·线性内潮方程残差（归一化）        —— 真正的 PINN 项

物理方程（单频 M2 近似，∂²/∂t² → −ω²）：
    ∂²/∂t²(ψ_zz) + N² ψ_xx = 0   ⇒   −ω² u_z + N² ψ_xx = 0,  ψ_z = u
残差按 |ω²u_z| + |N²ψ_xx| 归一化，无量纲。归一化后 λ 才有可比性
（15_physics_constrained_nn.py 里 L2 的教训：没归一化的软约束，权重怎么扫都是错的）。

同时报告「真值自身的归一化残差」——这是软约束能达到的下限，先看它有多大，
再判断约束是否值得加。
"""
import os, sys, argparse, json, time
import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__)); PROJ = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(PROJ, "src"))
from celt_resnn.models.fno import UNet2d  # noqa: E402

CASE = "schism_2dv_r01"
PERIOD_H = 12.4206          # M2
T_MIN, T_VAL = 4.0, 7.0     # 与 91 一致：忽略自振调整段，最后一天作验证
NX, NZ = 251, 61
NXC, NZC = 63, 21


# ---------------------------------------------------------------- 数据
def load_case():
    d = np.load(os.path.join(PROJ, "data", "ml", CASE + ".npz"))
    u = d["u"].astype("f4"); z = d["z"].astype("f4"); H = d["H"].astype("f4")
    t = d["t"]; x_km = d["x_km"].astype("f4"); elev = d["elev"].astype("f4")

    # 层厚（底界面取 -H），去掉深度平均得到斜压分量
    dz = np.diff(np.concatenate([(-H)[None, :, None] * np.ones((u.shape[0], 1, 1)), z], axis=2), axis=2)
    ubt = (u * dz).sum(2) / dz.sum(2)
    ubc = (u - ubt[:, :, None]).astype("f4")
    return ubc, z, H, t, x_km, elev


def load_N2(z, x_km):
    """把 CELT R01 的 N²(x,z)（1800×1024）插到 SCHISM 的 z(x,σ) 网格上。"""
    from scipy.interpolate import RegularGridInterpolator
    r = np.load(os.path.join(PROJ, "..", "R_results", "R01_results.npz"))
    zo, Xc, N2 = r["z_out"], r["X_km"], r["N2_interpolated_values"]
    N2 = np.clip(np.nan_to_num(N2, nan=0.0), 0.0, None)
    itp = RegularGridInterpolator((zo, Xc), N2, bounds_error=False, fill_value=None)
    depth = -z                                    # z 是负深度，zo 是正深度
    pts = np.stack([depth.ravel(), np.repeat(x_km, NZ)], axis=1)
    out = itp(pts).reshape(NX, NZ).astype("f4")
    print("N² 范围 %.2e – %.2e s⁻²（中位 %.2e）" % (out.min(), out.max(), np.median(out)))
    return out


# ---------------------------------------------------------------- 有限差分
def dz_deriv(f, z):
    """沿深度（最后一维）一阶导，非均匀网格，边界单侧。"""
    out = torch.empty_like(f)
    out[..., 1:-1] = (f[..., 2:] - f[..., :-2]) / (z[2:] - z[:-2] + 1e-6)
    out[..., 0] = (f[..., 1] - f[..., 0]) / (z[1] - z[0])
    out[..., -1] = (f[..., -1] - f[..., -2]) / (z[-1] - z[-2])
    return out


def dx_d2(f, x):
    """沿水平（倒数第二维）二阶导，非均匀网格（内部）。"""
    dx1 = (x[1:-1] - x[:-2])[None, :, None]
    dx2 = (x[2:] - x[1:-1])[None, :, None]
    d1 = (f[:, 1:-1] - f[:, :-2]) / dx1
    d2 = (f[:, 2:] - f[:, 1:-1]) / dx2
    out = torch.zeros_like(f)
    out[:, 1:-1] = (d2 - d1) / (0.5 * (dx1 + dx2))
    return out


def cumtrapz_z(u, z):
    """从底向上累积积分 ψ(z)=∫u dz，ψ(底)=0。"""
    dz = (z[1:] - z[:-1])[None, None, :]
    seg = 0.5 * (u[..., 1:] + u[..., :-1]) * dz
    psi = torch.zeros_like(u)
    psi[..., 1:] = torch.cumsum(seg, dim=-1)
    return psi


# ---------------------------------------------------------------- 模型
class PsiUNet(torch.nn.Module):
    """输出 ψ，再换算成零净输运的水平流速修正 u_corr = ∂ψ_c/∂z。"""

    def __init__(self, in_ch, base=24):
        super().__init__()
        self.net = UNet2d(in_ch, 1, base=base)

    def forward(self, x, z):
        psi = self.net(x)[:, 0]                       # (B,NX,NZ)
        # 去掉线性坡，令 ψ(底)=ψ(表)=0 ⇒ ∫u_corr dz ≡ 0（硬约束）
        ramp = torch.linspace(0.0, 1.0, NZ, device=psi.device)[None, None, :]
        psi = psi - (psi[..., :1] + ramp * (psi[..., -1:] - psi[..., :1]))
        return dz_deriv(psi, z)


# ---------------------------------------------------------------- 残差
def pde_residual(u_total, z, x, N2, omega):
    """返回归一化残差（无量纲）与原始残差。"""
    u_z = dz_deriv(u_total, z)
    psi = cumtrapz_z(u_total, z)
    psi_xx = dx_d2(psi, x)
    r = -omega ** 2 * u_z + N2 * psi_xx
    denom = omega ** 2 * u_z.abs() + (N2 * psi_xx).abs() + 1e-18
    rn = r / denom
    rn[:, :2] = 0.0; rn[:, -2:] = 0.0             # 水平两端不用（单侧差分）
    rn[..., :3] = 0.0                             # 近底 3 层 dz 太小、除法放大噪声
    return rn, r


# ---------------------------------------------------------------- 主流程
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="pinn", choices=["data", "psi", "pinn"])
    ap.add_argument("--lam", type=float, default=0.1)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--drop", default="", help="逗号分隔：H,sigma（消融地形与垂向位置输入）")
    ap.add_argument("--wloss", action="store_true", help="按层厚做体积加权损失")
    ap.add_argument("--tag", default=None)
    a = ap.parse_args()
    tag = a.tag or a.mode
    torch.manual_seed(a.seed); np.random.seed(a.seed)

    ubc, z, H, t, x_km, elev = load_case()
    N2 = load_N2(z[0], x_km)
    is_val = t >= T_VAL
    tr_mask = (~is_val) & (t >= T_MIN)
    scale = float(np.sqrt((ubc[tr_mask] ** 2).mean()))
    print("帧数 %d（训练 %d / 验证 %d），归一化尺度 %.4f m/s" % (len(t), tr_mask.sum(), is_val.sum(), scale))

    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    print("设备", dev)
    zt = torch.from_numpy(z[0, 0]).to(dev).float()       # 取第 0 列深度作差分网格（各列 σ 层结构相同）
    xt = torch.from_numpy(x_km).to(dev).float()
    Ht = torch.from_numpy(H).to(dev).float()
    N2t = torch.from_numpy(N2).to(dev).float()           # (NX,NZ)
    omega = 2 * np.pi / (PERIOD_H * 3600.0)
    # 层厚权重（体积加权用）：每列 61 层的实际厚度
    base_z = (-H)[:, None].astype("f4")
    dz_np = np.diff(np.concatenate([base_z, z[0]], axis=1), axis=1).astype("f4")
    wt = torch.from_numpy(dz_np / dz_np.mean()).to(dev).float()

    # 物理诊断：真值自身满足线性方程的程度
    with torch.no_grad():
        ut = torch.from_numpy(ubc).to(dev).float()
        rn_t, _ = pde_residual(ut, zt, xt, N2t[None], omega)
        ref = float(rn_t.abs().mean())
    print("真值自身归一化残差 |r|_mean = %.3f（软约束的理论下限参考）" % ref)

    sig = ((np.arange(NZ) + 0.5) / NZ).astype("f4")
    DROP = set(x.strip() for x in a.drop.split(",") if x.strip())

    def make(i):
        f = ubc[i] / scale
        t4 = torch.from_numpy(f)[None, None]
        c = F.interpolate(t4, size=(NXC, NZC), mode="bilinear", align_corners=False, antialias=True)
        up = F.interpolate(c, size=(NX, NZ), mode="bilinear", align_corners=False)[0, 0]
        ph = 2 * np.pi * (t[i] * 24.0 / PERIOD_H)
        ch_sig = torch.zeros(NX, NZ) if "sigma" in DROP else torch.from_numpy(sig)[None, :].expand(NX, NZ)
        ch_H = torch.zeros(NX, NZ) if "H" in DROP else (torch.from_numpy(H) / 3823.0)[:, None].expand(NX, NZ)
        ch = [up, ch_sig, ch_H,
              torch.full((NX, NZ), float(np.cos(ph))),
              torch.full((NX, NZ), float(np.sin(ph))),
              torch.full((NX, NZ), 1.0), torch.full((NX, NZ), 0.0)]
        return torch.stack(ch), torch.from_numpy(f), up

    tr_idx = np.where((~is_val) & (t >= T_MIN))[0]; va_idx = np.where(is_val)[0]
    tr = [make(i) for i in tr_idx]; va = [make(i) for i in va_idx]
    Xtr = torch.stack([s[0] for s in tr]).to(dev); Ytr = torch.stack([s[1] for s in tr]).to(dev)
    Btr = torch.stack([s[2] for s in tr]).to(dev)
    Xva = torch.stack([s[0] for s in va]).to(dev); Yva = torch.stack([s[1] for s in va]).to(dev)
    Bva = torch.stack([s[2] for s in va]).to(dev)

    net = (PsiUNet(7) if a.mode in ("psi", "pinn") else UNet2d(7, 1, base=24)).to(dev)
    print("参数量 %.3f M" % (sum(p.numel() for p in net.parameters()) / 1e6))
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)

    def forward(x):
        if a.mode in ("psi", "pinn"):
            return None, net(x, zt)                    # 已归一化的 u_corr
        return None, net(x)[:, 0]

    n = len(Xtr); hist = []
    for ep in range(a.epochs):
        net.train(); idx = np.random.permutation(n); tot = tot_r = 0.0
        for k in range(0, n, a.batch):
            b = idx[k:k + a.batch]
            x, y, base = Xtr[b], Ytr[b], Btr[b]
            _, corr = forward(x)
            pred = base + corr
            gy = torch.gradient(y, dim=2)[0]; gp = torch.gradient(pred, dim=2)[0]
            if a.wloss:            # 体积加权：按层厚，近底厚层才拿得到权重
                loss = ((pred - y) ** 2 * wt[None]).mean() + 0.3 * ((gp - gy) ** 2 * wt[None]).mean()
            else:
                loss = F.mse_loss(pred, y) + 0.3 * F.mse_loss(gp, gy)
            rv = 0.0
            if a.mode == "pinn" and a.lam > 0:
                utotal = pred * scale
                rn, _ = pde_residual(utotal, zt, xt, N2t[None], omega)
                rl = (rn ** 2).mean()
                loss = loss + a.lam * rl
                rv = float(rl)
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item() * len(b); tot_r += rv * len(b)
        sched.step()
        net.eval()
        with torch.no_grad():
            _, cva = forward(Xva); vp = Bva + cva
            vl = float(F.mse_loss(vp, Yva))
            vr = float((pde_residual(vp * scale, zt, xt, N2t[None], omega)[0] ** 2).mean())
        hist.append((ep, tot / n, vl, vr))
        if ep % 5 == 0 or ep == a.epochs - 1:
            print("ep %3d train %.5f val %.5f  val残差 %.4f" % (ep, tot / n, vl, vr))

    net.eval()
    with torch.no_grad():
        _, cva = forward(Xva); vp = Bva + cva
        p, y, bl = vp * scale, Yva * scale, Bva * scale
        rmse = float(torch.sqrt(((p - y) ** 2).mean()))
        rmse_b = float(torch.sqrt(((bl - y) ** 2).mean()))
        rel = float(torch.norm(p - y) / torch.norm(y))
        rel_b = float(torch.norm(bl - y) / torch.norm(y))
        rn_p, _ = pde_residual(p, zt, xt, N2t[None], omega)
        resid = float(rn_p.abs().mean())
        # 净输运比（用层厚加权）
        dzw = torch.diff(torch.cat([(-Ht)[None, :, None].expand(p.shape[0], NX, 1), torch.from_numpy(z[is_val]).to(dev)], 2), dim=2)
        net_tr = float((p * dzw).sum(2).abs().mean() / ((p.abs() * dzw).sum(2).mean() + 1e-12))

    res = dict(mode=a.mode, lam=a.lam, rmse=rmse, rmse_base=rmse_b,
               gain_pct=100 * (1 - rmse / rmse_b), relL2=rel, relL2_base=rel_b,
               relL2_vol=float(torch.sqrt((((p - y) ** 2) * wt[None]).sum() / wt.sum()) /
                               torch.sqrt(((y ** 2) * wt[None]).sum() / wt.sum())),
               wloss=a.wloss, drop=a.drop,
               resid_pred=resid, resid_truth=ref, net_transport_ratio=net_tr,
               scale=scale, params=sum(q.numel() for q in net.parameters()), seed=a.seed,
               epochs=a.epochs)
    os.makedirs(os.path.join(PROJ, "results"), exist_ok=True)
    json.dump(res, open(os.path.join(PROJ, "results", "pinn_r01_%s.json" % tag), "w"), indent=1, ensure_ascii=False)
    np.savez(os.path.join(PROJ, "results", "pinn_r01_%s.npz" % tag),
             pred=p.cpu().numpy().astype("f4"), truth=y.cpu().numpy().astype("f4"),
             base=bl.cpu().numpy().astype("f4"), resid=rn_p.cpu().numpy().astype("f4"),
             hist=np.array(hist), t_val=t[is_val])
    print(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
