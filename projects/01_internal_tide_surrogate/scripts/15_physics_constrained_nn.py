#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
15_physics_constrained_nn.py —— 物理约束残差网络（任务 3）

同一数据、同一划分、同一网络容量，比较四种设置：
  L        : 线性基线（u = u_LINEAR，不做修正）
  base     : 直接回归修正项 u_corr                     （只有数据项）
  L1       : 回归流函数 ψ，u_corr=(1/H)dψ/dσ，ψ(σ=0)=ψ(σ=1)=0
             → 修正场净输运 ∫u dz 恒为 0（硬约束，不额外要任何数据）
  L1+L2    : 再加能通量单调软约束（W_FLUX 可扫）
             a1(x)=mean(u·φ1(x))（逐列本地模态），F=½ρHc1 a1²
             loss += W_FLUX·mean(relu(F/F_in − 1.3))

数据：synthetic/residual_dataset.npz（L=CELT 线性场，eps=已知非线性"真值"）
划分：每 10 列留 1 列（插值协议，与 09 脚本一致）
运行：~/anaconda3/envs/ML/bin/python scripts/15_physics_constrained_nn.py
"""
import os
import json
import numpy as np
import torch
import torch.nn as nn
from scipy.linalg import eigh

torch.manual_seed(0); np.random.seed(0); torch.set_num_threads(4)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "synthetic", "residual_dataset.npz")
OUT = os.path.join(ROOT, "synthetic", "physics")
os.makedirs(OUT, exist_ok=True)

d = np.load(DATA)
X, sig, H, L, N2, eps, truth = (d["X"], d["sig"], d["H"], d["L"],
                                d["N2"], d["eps"], d["truth"])
NX, NS = L.shape
RHO, FLUX_CAP = 1027.0, 1.3
TJA1 = int(np.argmin(np.abs(X - 151.78)))
GEN = int(np.argmin(np.abs(X - 135.0)))

# ---------- 逐列第一斜压模态（本地 N²、本地水深） ----------
nz = NS - 2
phi_all = np.zeros((NX, NS))
c1_all = np.zeros(NX)
for i in range(NX):
    dzi = float(H[i]) / (NS - 1)
    Ai = (np.diag(np.full(nz, 2 / dzi**2))
          + np.diag(np.full(nz - 1, -1 / dzi**2), 1)
          + np.diag(np.full(nz - 1, -1 / dzi**2), -1))
    Bi = np.diag(N2[i, 1:-1])
    l, V = eigh(Ai, Bi)
    c1_all[i] = 1 / np.sqrt(np.abs(l[0]))
    Wv = np.zeros(NS); Wv[1:-1] = V[:, 0]
    p = np.gradient(Wv, dzi)
    p /= np.sqrt((p ** 2).mean())          # mean(φ1²)=1，故 a1=mean(u·φ1)
    phi_all[i] = p
print("逐列模态：c1 %.2f（深）→ %.2f（浅） m/s" % (c1_all[-1], c1_all[0]))

PHI_T = torch.tensor(phi_all, dtype=torch.float32)
C1_T = torch.tensor(c1_all, dtype=torch.float32)

# ---------- 线性场的复模态幅值 a1_L(x) ----------
# 单频 M2 场里，实测 Re(u) 会随相位穿过零点，不能直接当幅值；
# 必须用复振幅投影，才能得到与相位无关的能通量。
SRC = os.path.join(os.path.dirname(ROOT), "验证",
                   "section_start116_20p5_pass_TJA1_250km_1024pts_results.npz")
S = np.load(SRC)
uc_f, zf = S["u"], S["z_out"]
Uc = np.zeros((NX, NS), complex)
for i in range(NX):
    m = zf <= float(H[i])
    ss = zf[m] / float(H[i])
    Uc[i] = (np.interp(sig, ss, np.real(uc_f[i, m]))
             + 1j * np.interp(sig, ss, np.imag(uc_f[i, m])))
a1c = np.array([np.mean(Uc[i] * phi_all[i]) for i in range(NX)])
A1C_T = torch.tensor(np.real(a1c), dtype=torch.float32)
A1C_I = torch.tensor(np.imag(a1c), dtype=torch.float32)

def a1_of(u, idx):
    return (u * PHI_T[idx]).mean(dim=1)

# ---------- 入射能通量（深水端，x=250 km） ----------
a1_in = abs(a1c[-1])
F_IN = 0.5 * RHO * float(H[-1]) * float(c1_all[-1]) * a1_in ** 2
print("入射：|a1|=%.3f m/s，F_in=%.2f kW/m（H=%.0f m，c1=%.2f m/s）"
      % (a1_in, F_IN / 1e3, H[-1], c1_all[-1]))

def flux_ratio(u_corr, idx):
    """A = a1_L(复) + b(修正的实投影)；F=½ρHc|A|²"""
    b = a1_of(u_corr, idx)
    A = torch.abs(A1C_T[idx] + b + 1j * A1C_I[idx])
    F = 0.5 * RHO * torch.tensor(H[idx], dtype=torch.float32) * C1_T[idx] * A ** 2
    return F / F_IN

# ---------- 划分 ----------
HOLD = np.arange(0, NX, 10)
mask = np.ones(NX, bool); mask[HOLD] = False
train_cols = np.where(mask)[0]
print("训练列 %d，留出列 %d" % (train_cols.size, HOLD.size))

XSC, X0 = 50.0, 125.0
def feats(idx):
    xn = ((X[idx] - X0) / XSC)[:, None]
    sn = (2 * sig - 1)[None, :]
    xn = xn * np.ones((1, NS))
    sn = sn * np.ones((idx.size, 1))
    return np.stack([xn, sn, xn ** 2, sn ** 2, xn * sn], -1)

sig_t = torch.tensor(sig, dtype=torch.float32)

class Net(nn.Module):
    def __init__(self, width=128):
        super().__init__()
        self.f = nn.Sequential(nn.Linear(5, width), nn.Tanh(),
                               nn.Linear(width, width), nn.Tanh(),
                               nn.Linear(width, width), nn.Tanh(),
                               nn.Linear(width, 1))
    def forward(self, x):
        return self.f(x).squeeze(-1)

def psi_to_u(psi, Hcol):
    u = torch.zeros_like(psi)
    u[:, 1:-1] = (psi[:, 2:] - psi[:, :-2]) / (sig[2] - sig[0])
    u[:, 0] = (psi[:, 1] - psi[:, 0]) / (sig[1] - sig[0])
    u[:, -1] = (psi[:, -1] - psi[:, -2]) / (sig[-1] - sig[-2])
    return u / Hcol[:, None]

def transport(u):
    """净输运比：|∫u dz| / (H·max|u|)，离散即 |mean(u)|/max|u|"""
    return u.mean(dim=1).abs() / (u.abs().max(dim=1).values + 1e-12)

L_t, eps_t = torch.tensor(L, dtype=torch.float32), torch.tensor(eps, dtype=torch.float32)
H_t = torch.tensor(H, dtype=torch.float32)

def train(mode, w_flux=0.0, epochs=800, lr=1e-3, width=128):
    net = Net(width)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=2e-4)
    bs = 64
    for ep in range(epochs):
        perm = np.random.permutation(train_cols)
        for b0 in range(0, perm.size, bs):
            idx = perm[b0:b0 + bs]
            if idx.size < 8:
                continue
            raw = net(torch.tensor(feats(idx), dtype=torch.float32))
            if mode == "base":
                u = raw
            else:
                u = psi_to_u(sig_t * (1 - sig_t) * raw, H_t[idx])
            loss = ((u - eps_t[idx]) ** 2).mean()
            if w_flux > 0:
                r = flux_ratio(u, idx)
                loss = loss + w_flux * torch.relu(r - FLUX_CAP).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        sch.step()
    return net

def predict(net, mode, idx):
    with torch.no_grad():
        raw = net(torch.tensor(feats(idx), dtype=torch.float32))
        if mode == "base":
            return raw
        return psi_to_u(sig_t * (1 - sig_t) * raw, H_t[idx])

def evaluate(name, net, mode, idx=HOLD):
    u = predict(net, mode, idx)
    tot = u + L_t[idx]
    th = truth[idx]
    jt = int(np.argmin(np.abs(idx - TJA1)))
    jg = int(np.argmin(np.abs(idx - GEN)))
    ev = dict(rmse=float(((tot - th) ** 2).mean().sqrt()),
              rmse_sig=float(((tot - th) ** 2)[(eps_t[idx].abs() > 0.01)].mean().sqrt()),
              transport=float(transport(u).mean()),
              flux_max=float(flux_ratio(u, idx).max()),
              flux_tja1=float(flux_ratio(u, idx)[jt]),
              flux_gen=float(flux_ratio(u, idx)[jg]),
              flux=flux_ratio(u, idx).numpy(),
              u=u.numpy())
    print("  %-12s RMSE %.4f | 信号区 %.4f | 输运比 %.3f | F/F_in max %.2f | 生成区 %.2f | TJ-A1 %.2f"
          % (name, ev["rmse"], ev["rmse_sig"], ev["transport"],
             ev["flux_max"], ev["flux_gen"], ev["flux_tja1"]))
    return ev

if __name__ == "__main__":
    idx = HOLD
    # 线性基线
    tot0 = L_t[idx]
    zc = torch.zeros((idx.size, NS))
    ev0 = dict(rmse=float(((tot0 - truth[idx]) ** 2).mean().sqrt()),
               rmse_sig=float(((tot0 - truth[idx]) ** 2)[(eps_t[idx].abs() > 0.01)].mean().sqrt()),
               transport=0.0,
               flux_max=float(flux_ratio(tot0, idx).max()),
               flux_tja1=float(flux_ratio(tot0, idx)[int(np.argmin(np.abs(idx - TJA1)))]),
               flux_gen=float(flux_ratio(tot0, idx)[int(np.argmin(np.abs(idx - GEN)))]),
               flux=flux_ratio(tot0, idx).numpy())
    print("  %-12s RMSE %.4f | 信号区 %.4f | F/F_in max %.2f | 生成区 %.2f | TJ-A1 %.2f"
          % ("L(线性基线)", ev0["rmse"], ev0["rmse_sig"], ev0["flux_max"],
             ev0["flux_gen"], ev0["flux_tja1"]))

    runs = [("base", "base", 0.0), ("L1", "psi", 0.0),
            ("L1+L2(w=2)", "psi", 2.0), ("L1+L2(w=10)", "psi", 10.0)]
    results = {"L": {k: v for k, v in ev0.items() if k != "flux"}}
    preds = {"L": dict(flux=ev0["flux"])}
    for name, mode, wf in runs:
        print("训练 %s ..." % name)
        net = train(mode, wf)
        ev = evaluate(name, net, mode)
        results[name] = {k: v for k, v in ev.items() if k not in ("u", "flux")}
        preds[name] = dict(u=ev["u"], flux=ev["flux"])

    json.dump(results, open(os.path.join(OUT, "physics_metrics.json"), "w"),
              indent=2, ensure_ascii=False)
    np.savez(os.path.join(OUT, "physics_pred.npz"), hold=HOLD, X=X, sig=sig, H=H,
             L=L[HOLD], eps=eps[HOLD], truth=truth[HOLD],
             **{k + "_u": v["u"] for k, v in preds.items() if "u" in v},
             **{k + "_flux": v["flux"] for k, v in preds.items()})
    print("\n已保存 synthetic/physics/physics_metrics.json 与 physics_pred.npz")
