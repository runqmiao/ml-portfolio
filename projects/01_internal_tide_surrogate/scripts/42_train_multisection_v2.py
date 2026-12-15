#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
42_train_multisection_v2.py
把物理诊断（加性残差灵敏度 Re(A)/|A| ≈ 0.10，网络改不动结构，只能改幅度）翻译成网络设计，
在 45 条断面上比四种做法：

  B0   零修正
  B1   全局单系数 α·|L|L（不偷看测试断面）
  B2   逐列 oracle α(x)·|L|L（偷看真值，只做上界参考，不代表可部署能力）
  NN+  加性残差网络（原方案：直接回归残差垂向廓线）
  NN×  乘性残差网络（只回归每列一个 α，再乘以 |L|L —— 输出空间换成"幅度修正因子"）

指标：活跃区（|ε| ≥ 30% 该断面峰值）RMSE、全场 RMSE、逐断面胜负、R²。
输出：synthetic/multisection/multi_metrics_v2.json、multi_pred_v2.npz
运行环境：~/anaconda3/envs/ML/bin/python
"""
import os, json
import numpy as np
import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MS = os.path.join(ROOT, "synthetic", "multisection")
d = np.load(os.path.join(MS, "sections.npz"), allow_pickle=True)
names, groups, Ln, lgN2, Hn, sr, eps, Lx, amp = (
    d["names"], d["groups"], d["Ln"], d["lgN2"], d["Hn"], d["sr"],
    d["eps"], d["Lx"], d["amp"])
slope_n, sig_pyc, s_all, s_gen = d["slope_n"], d["sig_pyc"], d["s"], d["s_gen"]
NSEC, NX, NSIG = Ln.shape
Lre = Ln.real
Ere = eps.real
truth = Lre + Ere
q_full = np.abs(Lre) * Lre                     # |L|L（无量纲域）

active = np.abs(Ere) >= 0.3 * np.abs(Ere).max(axis=(1, 2))[:, None, None]
def rmse(a, b): return float(np.sqrt(np.mean((a - b) ** 2)))
def rmse_act(a, b, idx=None):
    m = active if idx is None else active[idx]
    return rmse(a[m], b[m])
def r2(a, b): return float(1 - np.sum((b - a) ** 2) / np.sum((a - a.mean()) ** 2))

def sec_feats(i):
    scl = np.column_stack([Hn[i], sr[i], np.full(NX, np.log10(amp[i])),
                           slope_n[i], sig_pyc[i],
                           np.abs(s_all[i] - s_gen[i]) / Lx[i]])
    return np.concatenate([Lre[i], Ln[i].imag, lgN2[i], scl], axis=1).astype(np.float32)

OM = 1.405189028e-04
FCO = 1.0e-4
def feats2(i):
    """在基础特征上加"临界性"：gamma = 局地底坡 / 特征坡度（Nash et al. 2004 口径）。"""
    base = sec_feats(i)
    n2b = 10 ** lgN2[i][:, -1]                       # 近底 N²
    sc = np.sqrt(np.clip((OM ** 2 - FCO ** 2) / np.maximum(n2b - OM ** 2, 1e-10), 0, None))
    gamma = slope_n[i] / np.maximum(sc, 1e-12)
    surf = np.abs(Ln[i][:, 0]);  bot = np.abs(Ln[i][:, -1])
    mid = np.abs(Ln[i]).max(axis=1)
    extra = np.column_stack([np.log10(np.maximum(gamma, 1e-3)), surf, bot, mid])
    return np.concatenate([base, extra], axis=1).astype(np.float32)

FCOL = sec_feats(0).shape[1]
FCOL2 = feats2(0).shape[1]

def train_add(tr, seed=11, epochs=400, feats=sec_feats):
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Linear(feats(0).shape[1], 128), nn.ReLU(),
                        nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, NSIG))
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-6)
    X = torch.from_numpy(np.concatenate([feats(i) for i in tr]))
    Y = torch.from_numpy(np.concatenate([Ere[i] for i in tr]))
    for _ in range(epochs):
        opt.zero_grad(); nn.MSELoss()(net(X), Y).backward(); opt.step()
    net.eval(); return net

def train_mul(tr, seed=11, epochs=400, feats=sec_feats):
    """只回归每列一个 α(x)：残差 = α·|L|L。"""
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Linear(feats(0).shape[1], 64), nn.ReLU(),
                        nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 1))
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-6)
    Xs, Qs, Ys = [], [], []
    for i in tr:
        x = feats(i); q = q_full[i]
        qq = (q * q).sum(axis=1, keepdims=True) + 1e-12
        a_or = ((q * Ere[i]).sum(axis=1, keepdims=True)) / qq    # 该列最优 α（训练集内可见）
        m = (qq.ravel() > 1e-6 * qq.max())                        # 只在有线性信号的列上算
        Xs.append(x[m]); Qs.append(q[m]); Ys.append(Ere[i][m])
    X = torch.from_numpy(np.concatenate(Xs)); Q = torch.from_numpy(np.concatenate(Qs))
    Y = torch.from_numpy(np.concatenate(Ys))
    for _ in range(epochs):
        opt.zero_grad()
        loss = nn.MSELoss()(net(X) * Q, Y)
        loss.backward(); opt.step()
    net.eval(); return net

def pred_add(net, idx, feats=sec_feats):
    with torch.no_grad():
        return np.stack([net(torch.from_numpy(feats(i))).numpy() for i in idx])

def pred_mul(net, idx, feats=sec_feats):
    out = []
    with torch.no_grad():
        for i in idx:
            a = net(torch.from_numpy(feats(i))).numpy()
            out.append(a * q_full[i])
    return np.stack(out)

fold_of = np.zeros(NSEC, dtype=int)
for g in np.unique(groups):
    idx = np.where(groups == g)[0]
    fold_of[idx] = np.arange(len(idx)) % 5

rows = []
eps_b1 = np.full(Ere.shape, np.nan); eps_b2 = np.full(Ere.shape, np.nan)
eps_add = np.full(Ere.shape, np.nan); eps_mul = np.full(Ere.shape, np.nan)
eps_mul2 = np.full(Ere.shape, np.nan)
for k in range(5):
    te, tr = np.where(fold_of == k)[0], np.where(fold_of != k)[0]
    q_tr, e_tr = q_full[tr].reshape(-1), Ere[tr].reshape(-1)
    alpha = float((q_tr * e_tr).sum() / (q_tr * q_tr).sum())
    eps_b1[te] = alpha * q_full[te]
    qq = (q_full[te] ** 2).sum(axis=2, keepdims=True) + 1e-12
    a_or = (q_full[te] * Ere[te]).sum(axis=2, keepdims=True) / qq
    eps_b2[te] = a_or * q_full[te]

    net_a = train_add(tr); eps_add[te] = pred_add(net_a, te)
    net_m = train_mul(tr); eps_mul[te] = pred_mul(net_m, te)
    net_m2 = train_mul(tr, feats=feats2); eps_mul2[te] = pred_mul(net_m2, te, feats=feats2)

    rows.append(dict(fold=k, n_train=int(tr.size), alpha=alpha,
                     act_B0=rmse_act(np.zeros_like(Ere[te]), Ere[te], te),
                     act_B1=rmse_act(eps_b1[te], Ere[te], te),
                     act_B2=rmse_act(eps_b2[te], Ere[te], te),
                     act_add=rmse_act(eps_add[te], Ere[te], te),
                     act_mul=rmse_act(eps_mul[te], Ere[te], te),
                     act_mul2=rmse_act(eps_mul2[te], Ere[te], te),
                     total_add=rmse(Lre[te] + eps_add[te], truth[te]),
                     total_mul=rmse(Lre[te] + eps_mul[te], truth[te]),
                     total_B1=rmse(Lre[te] + eps_b1[te], truth[te])))

def agg(key): return float(np.mean([r[key] for r in rows]))
def agg_sd(key): return float(np.std([r[key] for r in rows]))

oof = dict(
    act_B0=rmse_act(np.zeros_like(Ere), Ere), act_B1=rmse_act(eps_b1, Ere),
    act_B2=rmse_act(eps_b2, Ere), act_add=rmse_act(eps_add, Ere),
    act_mul=rmse_act(eps_mul, Ere), act_mul2=rmse_act(eps_mul2, Ere),
    total_B1=rmse(Lre + eps_b1, truth), total_add=rmse(Lre + eps_add, truth),
    total_mul=rmse(Lre + eps_mul, truth),
    r2_add=r2(Ere[active], eps_add[active]), r2_mul=r2(Ere[active], eps_mul[active]),
    r2_mul2=r2(Ere[active], eps_mul2[active]),
    r2_b1=r2(Ere[active], eps_b1[active]))

print("=== 45 断面、5 折留断面（活跃区）===")
for r in rows:
    print("fold%d: B0 %.4f  B1 %.4f  B2(oracle) %.4f | 加性 %.4f  乘性 %.4f  乘性+物理特征 %.4f"
          % (r["fold"], r["act_B0"], r["act_B1"], r["act_B2"], r["act_add"], r["act_mul"], r["act_mul2"]))
print("均值: B0 %.4f | B1 %.4f | 加性 %.4f | 乘性 %.4f | 乘性+物理特征 %.4f"
      % (agg("act_B0"), agg("act_B1"), agg("act_add"), agg("act_mul"), agg("act_mul2")))
print("OOF 活跃区 RMSE: B0 %.4f  B1 %.4f  B2 %.4f  加性 %.4f  乘性 %.4f"
      % (oof["act_B0"], oof["act_B1"], oof["act_B2"], oof["act_add"], oof["act_mul"]))
print("OOF 活跃区 R²: B1 %.3f 加性 %.3f 乘性 %.3f 乘性+物理 %.3f"
      % (oof["r2_b1"], oof["r2_add"], oof["r2_mul"], oof["r2_mul2"]))
print("相对 B1：加性 %+.1f%%，乘性 %+.1f%%，乘性+物理 %+.1f%%"
      % (100 * (1 - oof["act_add"] / oof["act_B1"]), 100 * (1 - oof["act_mul"] / oof["act_B1"]),
         100 * (1 - oof["act_mul2"] / oof["act_B1"])))

war_add = int(np.sum(rmse_act_per := [
    rmse(eps_add[i][active[i]], Ere[i][active[i]]) < rmse(eps_b1[i][active[i]], Ere[i][active[i]])
    for i in range(NSEC)]))
war_mul = int(np.sum([
    rmse(eps_mul[i][active[i]], Ere[i][active[i]]) < rmse(eps_b1[i][active[i]], Ere[i][active[i]])
    for i in range(NSEC)]))
war_mul2 = int(np.sum([rmse(eps_mul2[i][active[i]], Ere[i][active[i]]) <
                       rmse(eps_b1[i][active[i]], Ere[i][active[i]]) for i in range(NSEC)]))
print("逐断面胜负（vs B1）：加性赢 %d/45，乘性赢 %d/45，乘性+物理赢 %d/45"
      % (war_add, war_mul, war_mul2))

res = dict(folds=rows, oof=oof, win_add=war_add, win_mul=war_mul, win_mul2=war_mul2)
json.dump(res, open(os.path.join(MS, "multi_metrics_v2.json"), "w"), ensure_ascii=False, indent=2)
np.savez(os.path.join(MS, "multi_pred_v2.npz"), eps_B1=eps_b1, eps_B2=eps_b2,
         eps_add=eps_add, eps_mul=eps_mul, eps_mul2=eps_mul2, Ere=Ere,
         active=active, fold_of=fold_of)
print("已保存 multi_metrics_v2.json / multi_pred_v2.npz")
