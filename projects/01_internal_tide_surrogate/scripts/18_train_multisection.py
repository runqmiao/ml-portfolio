#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
18_train_multisection.py
跨断面残差学习：在 45 条断面上训练，留出未见断面做测试。

对比三条：
  B0  零修正（linear 直接当真值）
  B1  全局单系数 α·|Ln|Ln（α 只在训练断面上拟合）
  NN  多层感知机（输入：线性解实/虚部、log N²、H/Hmax、s/Lx；输出：残差垂向廓线）
以及"训练断面数"的消融：分别只用 4/8/16/32 条断面训练，测同一批留出断面，
看跨断面迁移随样本量的变化。

输出：synthetic/multisection/multi_metrics.json、multi_pred.npz
运行环境：~/anaconda3/envs/ML/bin/python（torch CPU）
"""
import os
import json
import numpy as np
import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MS = os.path.join(ROOT, "synthetic", "multisection")
d = np.load(os.path.join(MS, "sections.npz"), allow_pickle=True)
names, groups, Ln, lgN2, Hn, sr, eps, Lx, amp, Lall = (
    d["names"], d["groups"], d["Ln"], d["lgN2"], d["Hn"], d["sr"],
    d["eps"], d["Lx"], d["amp"], d["L"])
slope_n, sig_pyc, s_all, s_gen = d["slope_n"], d["sig_pyc"], d["s"], d["s_gen"]
NSEC, NX, NSIG = Ln.shape
Lre = Ln.real
Ere = eps.real
truth = Lre + Ere

# 特征：每列一个样本（NX 列），输出该列的残差垂向廓线（NSIG 层）
def sec_feats(i):
    # 物理引导特征：局地底坡、跃层 σ 位置、距最陡处（生成区）的相对距离
    scl = np.column_stack([Hn[i], sr[i], np.full(NX, np.log10(amp[i])),
                           slope_n[i], sig_pyc[i],
                           np.abs(s_all[i] - s_gen[i]) / Lx[i]])
    return np.concatenate([Lre[i], Ln[i].imag, lgN2[i], scl], axis=1).astype(np.float32)

def build_feats(sec_idx):
    X = np.concatenate([sec_feats(i) for i in sec_idx], axis=0)
    Y = np.concatenate([Ere[i] for i in sec_idx], axis=0)
    return X, Y

FCOL = sec_feats(0).shape[1]

def make_net(seed):
    torch.manual_seed(seed)
    return nn.Sequential(nn.Linear(FCOL, 128), nn.ReLU(),
                         nn.Linear(128, 128), nn.ReLU(),
                         nn.Linear(128, NSIG))

def train_nn(tr_sec, seed=11, epochs=400, lr=1e-3):
    net = make_net(seed)
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=1e-6)
    lossf = nn.MSELoss()
    X, Y = build_feats(tr_sec)
    xt, yt = torch.from_numpy(X), torch.from_numpy(Y)
    for _ in range(epochs):
        net.train(); opt.zero_grad(); loss = lossf(net(xt), yt); loss.backward(); opt.step()
    net.eval()
    return net

def predict(net, sec_idx):
    out = []
    with torch.no_grad():
        for i in sec_idx:
            out.append(net(torch.from_numpy(sec_feats(i))).numpy())
    return np.stack(out) if len(out) else np.empty((0, NX, NSIG))

def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))

# 活跃区：每条断面上 |ε| ≥ 30% 该断面峰值的像素（即真正有非线性修正的区域）
active = np.abs(Ere) >= 0.3 * np.abs(Ere).max(axis=(1, 2))[:, None, None]
def rmse_act(a, b, idx=None):
    m = active if idx is None else active[idx]
    return rmse(a[m], b[m])

# ---- 断面级 5 折划分（按组内序号均分，保证每折各组都有）----
fold_of = np.zeros(NSEC, dtype=int)
for g in np.unique(groups):
    idx = np.where(groups == g)[0]
    fold_of[idx] = np.arange(len(idx)) % 5

q_full = np.abs(Lre) * Lre                     # |L|L（归一域）
rows, eps_b1, eps_nn = [], np.full((NSEC, NX, NSIG), np.nan), np.full((NSEC, NX, NSIG), np.nan)
n_train_curve = []
for k in range(5):
    te = np.where(fold_of == k)[0]
    tr = np.where(fold_of != k)[0]
    agg = lambda arr: arr.reshape(-1)
    q_tr, e_tr = q_full[tr].reshape(-1), Ere[tr].reshape(-1)
    alpha = float((q_tr * e_tr).sum() / (q_tr * q_tr).sum())
    eps_b1[te] = alpha * q_full[te]

    net = train_nn(tr, seed=11)
    eps_nn[te] = predict(net, te)

    rows.append(dict(fold=k, n_train=int(tr.size), n_test=int(te.size),
                     alpha=alpha,
                     corr_B0=rmse(np.zeros_like(Ere[te]), Ere[te]),
                     corr_B1=rmse(eps_b1[te], Ere[te]),
                     corr_NN=rmse(eps_nn[te], Ere[te]),
                     total_B0=rmse(Lre[te], truth[te]),
                     total_B1=rmse(Lre[te] + eps_b1[te], truth[te]),
                     total_NN=rmse(Lre[te] + eps_nn[te], truth[te]),
                     act_B0=rmse_act(np.zeros_like(Ere[te]), Ere[te], te),
                     act_B1=rmse_act(eps_b1[te], Ere[te], te),
                     act_NN=rmse_act(eps_nn[te], Ere[te], te)))
    # 该折留出断面逐条明细
    for i in te:
        rows[-1].setdefault("per_section", []).append(dict(
            name=str(names[i]), group=str(groups[i]), amp=float(amp[i]),
            corr_B1=rmse(eps_b1[i], Ere[i]), corr_NN=rmse(eps_nn[i], Ere[i]),
            act_B1=rmse(eps_b1[i][active[i]], Ere[i][active[i]]),
            act_NN=rmse(eps_nn[i][active[i]], Ere[i][active[i]]),
            total_B1=rmse(Lre[i] + eps_b1[i], truth[i]),
            total_NN=rmse(Lre[i] + eps_nn[i], truth[i]))
        )

KEY = ("corr_B0", "corr_B1", "corr_NN", "total_B0", "total_B1", "total_NN",
       "act_B0", "act_B1", "act_NN")
fmean = {k: float(np.mean([r[k] for r in rows])) for k in KEY}
fsd = {k: float(np.std([r[k] for r in rows])) for k in KEY}

def r2(a, b):
    return float(1 - np.sum((b - a) ** 2) / np.sum((a - a.mean()) ** 2))

oof = dict(corr_B0=rmse(np.zeros_like(Ere), Ere), corr_B1=rmse(eps_b1, Ere),
           corr_NN=rmse(eps_nn, Ere), total_B0=rmse(Lre, truth),
           total_B1=rmse(Lre + eps_b1, truth), total_NN=rmse(Lre + eps_nn, truth),
           corr_r2_NN=r2(Ere, eps_nn), corr_r2_B1=r2(Ere, eps_b1),
           act_r2_NN=r2(Ere[active], eps_nn[active]),
           act_r2_B1=r2(Ere[active], eps_b1[active]),
           act_B0=rmse_act(np.zeros_like(Ere), Ere),
           act_B1=rmse_act(eps_b1, Ere), act_NN=rmse_act(eps_nn, Ere))

print("断面级 5 折（留出 %d/%d 条断面）" % (rows[0]["n_test"], NSEC))
for r in rows:
    print("fold%d 训练 %2d 条  α=%.4f | 修正 RMSE B0 %.4f B1 %.4f NN %.4f | 全场 B0 %.4f B1 %.4f NN %.4f"
          % (r["fold"], r["n_train"], r["alpha"], r["corr_B0"], r["corr_B1"], r["corr_NN"],
             r["total_B0"], r["total_B1"], r["total_NN"]))
print("均值: 修正 B0 %.4f  B1 %.4f  NN %.4f | 全场 B0 %.4f  B1 %.4f  NN %.4f"
      % (fmean["corr_B0"], fmean["corr_B1"], fmean["corr_NN"],
         fmean["total_B0"], fmean["total_B1"], fmean["total_NN"]))
print("活跃区（|ε|≥30%%峰）：B0 %.4f  B1 %.4f  NN %.4f | NN R² %.3f / B1 %.3f"
      % (oof["act_B0"], oof["act_B1"], oof["act_NN"], oof["act_r2_NN"], oof["act_r2_B1"]))
print("OOF: NN 修正项 R² %.3f（B1 %.3f）；NN 相对 B0 降 %.1f%%，相对 B1 降 %.1f%%"
      % (oof["corr_r2_NN"], oof["corr_r2_B1"],
         100 * (1 - oof["corr_NN"] / oof["corr_B0"]), 100 * (1 - oof["corr_NN"] / oof["corr_B1"])))

# ---- 消融：训练断面数 vs 留出断面误差 ----
te_fixed = np.where(fold_of == 0)[0]
pool = np.where(fold_of != 0)[0]
rng = np.random.default_rng(3)
order = pool[rng.permutation(pool.size)]
for n in (1, 2, 4, 8, 16, 30):
    tr = order[:n]
    net = train_nn(tr, seed=21, epochs=400)
    pred = predict(net, te_fixed)
    n_train_curve.append(dict(n_sections=int(n),
                              corr_NN=rmse(pred, Ere[te_fixed]),
                              act_NN=rmse_act(pred, Ere[te_fixed], te_fixed),
                              total_NN=rmse(Lre[te_fixed] + pred, truth[te_fixed])))
# 逐条留出断面的胜负统计
per = [p for r in rows for p in r["per_section"]]
nn_better = sum(1 for p in per if p["act_NN"] < p["act_B1"])
print("留出断面 %d 条中，活跃区 NN 优于 B1 的有 %d 条" % (len(per), nn_better))
print("训练断面数消融（同一批留出断面）：" +
      "，".join("%d 条→%.4f" % (c["n_sections"], c["corr_NN"]) for c in n_train_curve))

# 物理单位：把无量纲误差乘回各断面峰值振幅 amp（m/s）
def rmse_ms(res_field):
    """活跃区、物理单位：sqrt(mean(amp²·残差误差²))，逐断面算再取平均"""
    vals = []
    for i in range(NSEC):
        e = (res_field[i] - Ere[i])[active[i]]
        vals.append(float(np.sqrt(np.mean((amp[i] * e) ** 2))))
    return float(np.mean(vals))

ms_ms = dict(B0=rmse_ms(np.zeros_like(Ere)), B1=rmse_ms(eps_b1), NN=rmse_ms(eps_nn))
print("活跃区物理单位 RMSE（乘回 amp）：B0 %.4f  B1 %.4f  NN %.4f m/s"
      % (ms_ms["B0"], ms_ms["B1"], ms_ms["NN"]))

res = dict(n_sections=int(NSEC), n_cols=int(NX), n_sigma=int(NSIG),
           folds=rows, fold_mean=fmean, fold_sd=fsd, oof=oof,
           n_train_curve=n_train_curve, epochs=400, rmse_ms=ms_ms,
           alpha_fold_range=[float(min(r["alpha"] for r in rows)),
                             float(max(r["alpha"] for r in rows))])
json.dump(res, open(os.path.join(MS, "multi_metrics.json"), "w"), ensure_ascii=False, indent=2)
np.savez(os.path.join(MS, "multi_pred.npz"),
         names=names, groups=groups, Lx=Lx, Lre=Lre, Ere=Ere, truth=truth,
         eps_B1=eps_b1, eps_NN=eps_nn, fold_of=fold_of, amp=amp)
print("已保存 multi_metrics.json / multi_pred.npz")
