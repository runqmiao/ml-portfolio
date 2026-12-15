#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
09_train_residual_nn.py
在合成残差数据集上训练"残差网络"，用留块交叉验证（block CV）评估，
避免"训练区无信号、测试区靠外推"的伪失败。

切分：沿断面 250 km 等分 5 块（每块约 50 km），轮流留 1 块做测试，训练用其余 4 块。
对比三条基线：
  B0 零修正（直接用线性解）
  B1 全局单系数 α·|L|L/U0（不考虑 x 依赖，α 只在训练块上拟合）
  B2 残差网络
输出：synthetic/residual_metrics.json、synthetic/residual_pred.npz（含 OOF 预测）
运行环境：~/anaconda3/envs/ML/bin/python（torch CPU）
"""
import os
import json
import numpy as np
import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SYN = os.path.join(ROOT, "synthetic")
TAG = os.environ.get("TAG", "")
d = np.load(os.path.join(SYN, "residual_dataset%s.npz" % TAG))
X, sig, H, L, N2, eps, truth = (d["X"], d["sig"], d["H"], d["L"], d["N2"],
                                d["eps"], d["truth"])
U0 = float(d["U0"])

L_sc = L / U0
lgN2 = (np.log10(np.maximum(N2, 1e-8)) + 7.0) / 3.0
hsc = H / 3000.0
xsc = X / 250.0
amp = np.abs(L).max(axis=1) / U0
feat = np.concatenate([L_sc, lgN2, hsc[:, None], xsc[:, None], amp[:, None]], axis=1).astype(np.float32)
y = (eps / U0).astype(np.float32)
q_full = (np.abs(L) * L / U0)

NFOLD = 5
edges = np.linspace(0, X.max() + 1e-6, NFOLD + 1)
fold = np.clip(np.digitize(X, edges[1:-1]), 0, NFOLD - 1)

def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))

eps_b1 = np.full_like(eps, np.nan)
eps_nn = np.full_like(eps, np.nan)
fold_rows = []
hist_all = []

for k in range(NFOLD):
    m_te = fold == k
    m_tr = ~m_te
    # B1：只用训练块拟合 α
    q = q_full[m_tr]
    alpha = float((q * eps[m_tr]).sum() / (q * q).sum())
    eps_b1[m_te] = alpha * q_full[m_te]

    torch.manual_seed(100 + k)
    net = nn.Sequential(nn.Linear(feat.shape[1], 128), nn.ReLU(),
                        nn.Linear(128, 128), nn.ReLU(),
                        nn.Linear(128, L.shape[1]))
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-6)
    lossf = nn.MSELoss()
    ft, yt = torch.from_numpy(feat[m_tr]), torch.from_numpy(y[m_tr])
    for ep in range(500):
        net.train(); opt.zero_grad()
        loss = lossf(net(ft), yt); loss.backward(); opt.step()
        hist_all.append(loss.item())
    net.eval()
    with torch.no_grad():
        eps_nn[m_te] = net(torch.from_numpy(feat[m_te])).numpy().astype(np.float64) * U0

    row = dict(fold=k, x_range=[float(X[m_te].min()), float(X[m_te].max())],
               alpha=alpha,
               corr_B0=rmse(np.zeros_like(eps[m_te]), eps[m_te]),
               corr_B1=rmse(eps_b1[m_te], eps[m_te]),
               corr_NN=rmse(eps_nn[m_te], eps[m_te]),
               total_B0=rmse(L[m_te], truth[m_te]),
               total_B1=rmse(L[m_te] + eps_b1[m_te], truth[m_te]),
               total_NN=rmse(L[m_te] + eps_nn[m_te], truth[m_te]))
    fold_rows.append(row)

# 全体 OOF 指标
def r2(a, b):
    return float(1 - np.sum((b - a) ** 2) / np.sum((a - a.mean()) ** 2))

agg = {"corr_B0": rmse(np.zeros_like(eps), eps), "corr_B1": rmse(eps_b1, eps),
       "corr_NN": rmse(eps_nn, eps),
       "total_B0": rmse(L, truth), "total_B1": rmse(L + eps_b1, truth),
       "total_NN": rmse(L + eps_nn, truth),
       "corr_r2_B1": r2(eps, eps_b1), "corr_r2_NN": r2(eps, eps_nn)}
fold_mean = {k: float(np.mean([r[k] for r in fold_rows]))
             for k in ("corr_B0", "corr_B1", "corr_NN", "total_B0", "total_B1", "total_NN")}
fold_sd = {k: float(np.std([r[k] for r in fold_rows]))
           for k in ("corr_B0", "corr_B1", "corr_NN", "total_B0", "total_B1", "total_NN")}

print("5 折留块交叉验证（每折约 %.0f km）" % (X.max() / NFOLD))
print("        修正项 RMSE (m/s)            全场 RMSE (m/s)")
for r in fold_rows:
    print("fold%d x=%3.0f–%3.0f  B0 %.4f  B1 %.4f  NN %.4f | B0 %.4f  B1 %.4f  NN %.4f"
          % (r["fold"], r["x_range"][0], r["x_range"][1],
             r["corr_B0"], r["corr_B1"], r["corr_NN"],
             r["total_B0"], r["total_B1"], r["total_NN"]))
print("均值±标准差: 修正 B0 %.4f  B1 %.4f  NN %.4f | 全场 B0 %.4f  B1 %.4f  NN %.4f"
      % (fold_mean["corr_B0"], fold_mean["corr_B1"], fold_mean["corr_NN"],
         fold_mean["total_B0"], fold_mean["total_B1"], fold_mean["total_NN"]))
print("标准差:     修正 B0 %.4f  B1 %.4f  NN %.4f | 全场 B0 %.4f  B1 %.4f  NN %.4f"
      % (fold_sd["corr_B0"], fold_sd["corr_B1"], fold_sd["corr_NN"],
         fold_sd["total_B0"], fold_sd["total_B1"], fold_sd["total_NN"]))
print("OOF 汇总: NN 相对 B0 修正项降 %.1f%%，相对 B1 降 %.1f%%"
      % (100 * (1 - agg["corr_NN"] / agg["corr_B0"]),
         100 * (1 - agg["corr_NN"] / agg["corr_B1"])))

# ---------- 协议 2：交错小块留出（插值测试）----------
# 每 10 列为一组，每 5 组留 1 组（约 20%），其余参与训练。
# 目的：让训练集里能看到"有信号"的列，检验网络在信号区的插值能力，
# 与协议 1（整块留出，本质是外推）区分开。
GRP, KEEP = 10, 5
gid = (np.arange(X.size) // GRP) % KEEP
m_te2 = gid == KEEP - 1
m_tr2 = ~m_te2

q2 = q_full[m_tr2]
alpha2 = float((q2 * eps[m_tr2]).sum() / (q2 * q2).sum())
eps_b1_i = alpha2 * q_full

torch.manual_seed(7)
net2 = nn.Sequential(nn.Linear(feat.shape[1], 128), nn.ReLU(),
                     nn.Linear(128, 128), nn.ReLU(),
                     nn.Linear(128, L.shape[1]))
opt2 = torch.optim.Adam(net2.parameters(), lr=1e-3, weight_decay=1e-6)
f2, y2 = torch.from_numpy(feat[m_tr2]), torch.from_numpy(y[m_tr2])
for ep in range(500):
    net2.train(); opt2.zero_grad()
    loss = lossf(net2(f2), y2); loss.backward(); opt2.step()
net2.eval()
with torch.no_grad():
    eps_nn_i = net2(torch.from_numpy(feat)).numpy().astype(np.float64) * U0
    eps_nn_i = np.where(m_te2[:, None], eps_nn_i, np.nan)   # 只保留留出列的预测

interp = dict(alpha=alpha2, n_train=int(m_tr2.sum()), n_test=int(m_te2.sum()),
              corr_B0=rmse(np.zeros_like(eps[m_te2]), eps[m_te2]),
              corr_B1=rmse(eps_b1_i[m_te2], eps[m_te2]),
              corr_NN=rmse(eps_nn_i[m_te2], eps[m_te2]),
              total_B0=rmse(L[m_te2], truth[m_te2]),
              total_B1=rmse(L[m_te2] + eps_b1_i[m_te2], truth[m_te2]),
              total_NN=rmse(L[m_te2] + eps_nn_i[m_te2], truth[m_te2]),
              corr_r2_NN=r2(eps[m_te2], eps_nn_i[m_te2]),
              corr_r2_B1=r2(eps[m_te2], eps_b1_i[m_te2]))
print("[协议2 交错插值] 留出 %d 列：修正项 RMSE B0 %.4f → B1 %.4f → NN %.4f m/s"
      % (m_te2.sum(), interp["corr_B0"], interp["corr_B1"], interp["corr_NN"]))
print("                  全场 RMSE B0 %.4f → B1 %.4f → NN %.4f；NN 修正项 R² %.3f"
      % (interp["total_B0"], interp["total_B1"], interp["total_NN"], interp["corr_r2_NN"]))
print("                  NN 相对 B0 降 %.1f%%，相对 B1 降 %.1f%%"
      % (100 * (1 - interp["corr_NN"] / interp["corr_B0"]),
         100 * (1 - interp["corr_NN"] / interp["corr_B1"])))

res = dict(n_fold=NFOLD, folds=fold_rows, fold_mean=fold_mean, fold_sd=fold_sd,
           oof=agg, interp=interp, n_cols=int(X.size), epochs_per_fold=500)
json.dump(res, open(os.path.join(SYN, "residual_metrics%s.json" % TAG), "w"),
          ensure_ascii=False, indent=2)
np.savez(os.path.join(SYN, "residual_pred%s.npz" % TAG),
         X=X, sig=sig, L=L, eps=eps, truth=truth, lam=d["lam"],
         eps_b0=np.zeros_like(eps), eps_b1=eps_b1, eps_nn=eps_nn,
         eps_b1_interp=eps_b1_i, eps_nn_interp=eps_nn_i, m_te_interp=m_te2,
         fold=fold, hist_tr=np.array(hist_all))
print("已保存 residual_metrics%s.json / residual_pred%s.npz" % (TAG, TAG))
