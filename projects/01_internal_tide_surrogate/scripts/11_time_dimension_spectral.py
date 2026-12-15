#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
11_time_dimension.py —— 给 CELT + 残差网络加时间维（M2 时序 + M4 二倍频）

做法：
1. 把 CELT 复振幅 û(x,σ) 当 M2 分量，生成线性时序
       u_lin(t) = Re( û · exp(-iωt) )
2. 构造带二倍频的非线性真值
       ε(t) = λ(x)·g(σ)·u_lin·|u_lin|/U0              （同频非线性失真）
            + λ4(x)·g2(σ)·Re( û²/U0 · exp(-2iωt) )     （M4 二倍频，相位锁 2φ）
       Truth = u_lin + ε
3. 训练相位感知残差网络：输入 = [u_lin(t) 剖面, cosωt, sinωt, N², H, x, 幅度]
4. 评估：交错留块（插值）+ 频域检验（M4 振幅误差与相位误差）

输出：synthetic/time_dim/time_dataset.npz、time_metrics.json、time_pred.npz
运行环境：~/anaconda3/envs/ML/bin/python（torch CPU）
"""
import os
import json
import numpy as np
import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(os.path.dirname(ROOT), "验证",
                   "section_start116_20p5_pass_TJA1_250km_1024pts_results.npz")
OUT = os.path.join(ROOT, "synthetic", "time_dim_spectral")
os.makedirs(OUT, exist_ok=True)

# ---------- 1. 读 CELT 复振幅并重采样到 σ ----------
d = np.load(SRC)
u, X, z, H = d["u"], d["X_km"], d["z_out"], d["H_profile"]
N2raw = d["N2_interpolated_values"]
NSIG, U0 = 50, 0.5
sig = np.linspace(0.02, 0.98, NSIG)
nx = X.size
U = np.full((nx, NSIG), np.nan + 0j)
NN2 = np.full((nx, NSIG), np.nan)
for i in range(nx):
    m = z <= H[i]
    s_i = z[m] / H[i]
    U[i] = (np.interp(sig, s_i, np.real(u[i, m]), left=np.nan, right=np.nan)
            + 1j * np.interp(sig, s_i, np.imag(u[i, m]), left=np.nan, right=np.nan))
    NN2[i] = np.interp(sig, s_i, N2raw[m, i], left=np.nan, right=np.nan)
for arr in (U, NN2):
    for i in range(nx):
        bad = ~np.isfinite(arr[i])
        if bad.any():
            arr[i, bad] = np.interp(sig[bad], sig[~bad], arr[i, ~bad])

# ---------- 2. 时间序列与真值 ----------
OMEGA = 2 * np.pi / (12.42 * 3600)      # M2
NPH = 24                                 # 每小时一个相位，覆盖一个 M2 周期
tsec = np.arange(NPH) * (12.42 * 3600 / NPH)
phase = OMEGA * tsec

lam = 0.12 * np.exp(-((X - 135.0) / 35.0) ** 2)
lam4 = 0.05 * np.exp(-((X - 150.0) / 40.0) ** 2)
sig_pyc = sig[np.argmax(NN2, axis=1)]
g = np.exp(-((sig[None, :] - sig_pyc[:, None]) / 0.15) ** 2)
g2 = np.exp(-((sig[None, :] - sig_pyc[:, None]) / 0.12) ** 2)

amp = np.abs(U)
u0 = np.where(amp > 1e-12, U / np.maximum(amp, 1e-12), 0)   # 单位相位因子

u_lin = np.empty((nx, NSIG, NPH))
eps = np.empty((nx, NSIG, NPH))
for k, ph in enumerate(phase):
    lin = np.real(U * np.exp(-1j * ph))
    u_lin[:, :, k] = lin
    e1 = lam[:, None] * g * lin * np.abs(lin) / U0
    e2 = lam4[:, None] * g2 * (amp ** 2 / U0) * np.cos(2 * (np.angle(U) - ph))
    eps[:, :, k] = e1 + e2
truth = u_lin + eps
eps_ph = eps.transpose(0, 2, 1)          # (nx, NPH, NSIG) 便于逐相位训练
truth_ph = truth.transpose(0, 2, 1)

print("真值量级：线性峰 %.3f，修正峰 %.3f，M4 峰 %.3f m/s"
      % (np.abs(u_lin).max(), np.abs(eps).max(),
         np.abs(lam4[:, None] * g2 * amp ** 2 / U0).max()))

# ---------- 3. 特征 ----------
lgN2 = (np.log10(np.maximum(NN2, 1e-8)) + 7.0) / 3.0
hsc = H / 3000.0
xsc = X / 250.0
amp_sc = amp.max(axis=1) / U0

X_list, Y_list = [], []
for k, ph in enumerate(phase):
    fe = np.concatenate([
        u_lin[:, :, k] / U0,
        lgN2,
        np.full((nx, 1), np.cos(ph)),
        np.full((nx, 1), np.sin(ph)),
        hsc[:, None], xsc[:, None], amp_sc[:, None],
    ], axis=1).astype(np.float32)
    X_list.append(fe)
    Y_list.append((eps_ph[:, k, :] / U0).astype(np.float32))

FEAT = np.stack(X_list, axis=1)          # (nx, NPH, F)
Y = np.stack(Y_list, axis=1)             # (nx, NPH, NSIG)

# ---------- 4. 交错留块划分 ----------
GRP, KEEP = 10, 5
gid = (np.arange(nx) // GRP) % KEEP
m_te = gid == KEEP - 1
m_tr = ~m_te

ft = torch.from_numpy(FEAT[m_tr])
yt = torch.from_numpy(Y[m_tr])

torch.manual_seed(11)
net = nn.Sequential(nn.Linear(FEAT.shape[-1], 160), nn.ReLU(),
                    nn.Linear(160, 160), nn.ReLU(),
                    nn.Linear(160, NSIG))
opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-6)
lossf = nn.MSELoss()

# 频域监督：把预测投影到 2ω 子空间再比复振幅
c2re = torch.from_numpy(np.cos(2 * phase).astype(np.float32))
c2im = torch.from_numpy(np.sin(2 * phase).astype(np.float32))
W_SPEC = 15.0
NCOL = ft.shape[0]

hist = []
for ep in range(2500):
    net.train()
    if ep == 1800:
        for g in opt.param_groups:
            g["lr"] = 2e-4
    idx = torch.randint(0, NCOL, (128,))
    xb, yb = ft[idx], yt[idx]
    pred = net(xb.reshape(-1, xb.shape[-1])).reshape(128, NPH, NSIG)
    loss_t = lossf(pred, yb)
    zr_p = (pred * c2re.view(1, NPH, 1)).sum(1) / NPH
    zi_p = (pred * c2im.view(1, NPH, 1)).sum(1) / NPH
    zr_t = (yb * c2re.view(1, NPH, 1)).sum(1) / NPH
    zi_t = (yb * c2im.view(1, NPH, 1)).sum(1) / NPH
    loss_s = lossf(zr_p, zr_t) + lossf(zi_p, zi_t)
    loss = loss_t + W_SPEC * loss_s
    opt.zero_grad(); loss.backward(); opt.step()
    hist.append(float(loss_t))

net.eval()
fv = torch.from_numpy(FEAT[m_te])
with torch.no_grad():
    eps_nn = net(fv.reshape(-1, fv.shape[-1])).numpy().astype(np.float64).reshape(m_te.sum(), NPH, NSIG) * U0

# 全局单系数基线（只用训练列拟合，作用于同频项）
alpha = float((np.abs(u_lin[m_tr]) * u_lin[m_tr] / U0 * eps[m_tr]).sum()
              / ((np.abs(u_lin[m_tr]) * u_lin[m_tr] / U0) ** 2).sum())
eps_b1 = (alpha * np.abs(u_lin) * u_lin / U0).transpose(0, 2, 1)

# ---------- 5. 指标 ----------
def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))

res = {"alpha": alpha, "n_train": int(m_tr.sum()), "n_test": int(m_te.sum()),
       "n_phase": NPH, "final_loss": hist[-1]}
corr_b0 = rmse(np.zeros_like(eps_ph[m_te]), eps_ph[m_te])
corr_b1 = rmse(eps_b1[m_te], eps_ph[m_te])
corr_nn = rmse(eps_nn, eps_ph[m_te])
res.update(corr_B0=corr_b0, corr_B1=corr_b1, corr_NN=corr_nn,
           gain_vs_B0=float(1 - corr_nn / corr_b0), gain_vs_B1=float(1 - corr_nn / corr_b1))

# 频域检验：对每列做 2ω 谐波拟合（真值 vs 预测）
def fit_m4(field):
    c2 = np.exp(-2j * phase)[None, :, None]
    num = (field * c2).sum(axis=1)
    den = (np.abs(c2) ** 2).sum()
    return 2 * num / den          # 复振幅

A4_true = fit_m4(eps_ph[m_te])
A4_pred = fit_m4(eps_nn)
A4_b1 = fit_m4(eps_b1[m_te])
# 逐列取 |A4| 最大的那一层，避免近零层把统计稀释
a_t = np.abs(A4_true)
j = a_t.argmax(axis=1)
rows = np.arange(a_t.shape[0])
amp_t = a_t[rows, j]
amp_p = np.abs(A4_pred)[rows, j]
amp_b = np.abs(A4_b1)[rows, j]
ph_err = np.degrees(np.abs(np.angle(A4_pred[rows, j] * np.conj(A4_true[rows, j]))))
sel = amp_t > 0.3 * amp_t.max()
res["M4"] = {
    "n_cols": int(sel.sum()),
    "amp_true_mean": float(amp_t[sel].mean()),
    "amp_err_rel": float(np.abs(amp_p - amp_t)[sel].mean() / amp_t[sel].mean()),
    "phase_err_absdeg_mean": float(ph_err[sel].mean()),
    "B1_amp_err_rel": float(np.abs(amp_b - amp_t)[sel].mean() / amp_t[sel].mean()),
}
print("M4（%d 列）：真值振幅均值 %.4f m/s，NN 相对振幅误差 %.1f%%，相位误差均值 %.1f°；B1 相对误差 %.1f%%"
      % (sel.sum(), res["M4"]["amp_true_mean"], 100 * res["M4"]["amp_err_rel"],
         res["M4"]["phase_err_absdeg_mean"], 100 * res["M4"]["B1_amp_err_rel"]))

json.dump(res, open(os.path.join(OUT, "time_metrics_spectral.json"), "w"), ensure_ascii=False, indent=2)
np.savez(os.path.join(OUT, "time_pred_spectral.npz"),
         X=X, sig=sig, phase=phase, u_lin=u_lin, eps=eps, truth=truth,
         eps_ph=eps_ph, eps_b1_ph=eps_b1,
         eps_b1=eps_b1, eps_nn=eps_nn, m_te=m_te, lam=lam, lam4=lam4,
         A4_true=A4_true, A4_pred=A4_pred, A4_b1=A4_b1, sel=sel,
         hist=np.array(hist), feat_dim=FEAT.shape[-1])
print("已保存 time_metrics.json / time_pred.npz")
