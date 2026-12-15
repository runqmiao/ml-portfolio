#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
44_feature_ablation.py
输出空间固定为乘性残差（α(x)·|L|L），只改输入特征，看误差能不能从 B1 往 oracle 靠近。

特征三档：
  F1 基础：L 实部、L 虚部、log N² 廓线、H、底坡、跃层位置、到生成区距离
  F2 +临界性：log10(γ = 底坡/特征坡度) + 表/底/峰值振幅
  F3 +结构与相位：|L|² 的重心 σc、垂向展宽、深度积分能量 log10(Σ|L|²Δσ)、
                   峰值所在 σ 处的 sin/cos 相位、近底 sin/cos 相位
输出：synthetic/multisection/feature_ablation.json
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
Lre, Eim = Ln.real, Ln.imag
Ere = eps.real
truth = Lre + Ere
q_full = np.abs(Lre) * Lre

active = np.abs(Ere) >= 0.3 * np.abs(Ere).max(axis=(1, 2))[:, None, None]
def rmse(a, b): return float(np.sqrt(np.mean((a - b) ** 2)))
def rmse_act(a, b, idx): return rmse(a[active[idx]], b[active[idx]])
def r2(a, b): return float(1 - np.sum((b - a) ** 2) / np.sum((a - a.mean()) ** 2))

OM = 1.405189028e-04
FCO = 1.0e-4
SIG = np.linspace(0.02, 0.98, NSIG)

def base(i):
    scl = np.column_stack([Hn[i], sr[i], np.full(NX, np.log10(amp[i])),
                           slope_n[i], sig_pyc[i],
                           np.abs(s_all[i] - s_gen[i]) / Lx[i]])
    return np.concatenate([Lre[i], Ln[i].imag, lgN2[i], scl], axis=1).astype(np.float32)

def gamma_of(i):
    n2b = 10 ** lgN2[i][:, -1]
    sc = np.sqrt(np.clip((OM ** 2 - FCO ** 2) / np.maximum(n2b - OM ** 2, 1e-10), 0, None))
    return slope_n[i] / np.maximum(sc, 1e-12)

def f2(i):
    lg = np.log10(np.maximum(gamma_of(i), 1e-3))
    surf, bot = np.abs(Ln[i][:, 0]), np.abs(Ln[i][:, -1])
    mid = np.abs(Ln[i]).max(axis=1)
    return np.concatenate([base(i), np.column_stack([lg, surf, bot, mid])], axis=1).astype(np.float32)

def f3(i):
    a2 = np.abs(Ln[i]) ** 2
    w = a2 / np.maximum(a2.sum(axis=1, keepdims=True), 1e-12)
    sc = (w * SIG[None, :]).sum(axis=1)                  # |L|² 重心
    sp = np.sqrt(np.maximum((w * (SIG[None, :] - sc[:, None]) ** 2).sum(axis=1), 0))
    en = np.log10(np.maximum(a2.sum(axis=1) * (SIG[1] - SIG[0]), 1e-12))
    ipk = np.abs(Ln[i]).argmax(axis=1)
    ph_pk = np.angle(Ln[i][np.arange(NX), ipk])
    ph_bt = np.angle(Ln[i][:, -1])
    return np.concatenate([f2(i), np.column_stack([sc, sp, en,
                                                   np.sin(ph_pk), np.cos(ph_pk),
                                                   np.sin(ph_bt), np.cos(ph_bt)])], axis=1).astype(np.float32)

FEATS = {"F1": base, "F2": f2, "F3": f3}

def train_mul(tr, feats, seed=11, epochs=500):
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Linear(feats(0).shape[1], 64), nn.ReLU(),
                        nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 1))
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-6)
    Xs, Qs, Ys = [], [], []
    for i in tr:
        x, q = feats(i), q_full[i]
        qq = (q * q).sum(axis=1, keepdims=True)
        m = (qq.ravel() > 1e-6 * qq.max())
        Xs.append(x[m]); Qs.append(q[m]); Ys.append(Ere[i][m])
    X = torch.from_numpy(np.concatenate(Xs)); Q = torch.from_numpy(np.concatenate(Qs))
    Y = torch.from_numpy(np.concatenate(Ys))
    for _ in range(epochs):
        opt.zero_grad(); nn.MSELoss()(net(X) * Q, Y).backward(); opt.step()
    net.eval(); return net

def pred(net, idx, feats):
    out = []
    with torch.no_grad():
        for i in idx:
            out.append(net(torch.from_numpy(feats(i))).numpy() * q_full[i])
    return np.stack(out)

fold_of = np.zeros(NSEC, dtype=int)
for g in np.unique(groups):
    idx = np.where(groups == g)[0]
    fold_of[idx] = np.arange(len(idx)) % 5

q_tr_all = q_full.reshape(-1)
alpha = float((q_tr_all * Ere.reshape(-1)).sum() / (q_tr_all ** 2).sum())
eps_b1 = alpha * q_full
qq = (q_full ** 2).sum(axis=2, keepdims=True)
eps_oracle = ((q_full * Ere).sum(axis=2, keepdims=True) / qq) * q_full

rep = {}
saved = {}
for tag, feats in FEATS.items():
    eps = np.full(Ere.shape, np.nan)
    per_fold = []
    for k in range(5):
        te, tr = np.where(fold_of == k)[0], np.where(fold_of != k)[0]
        net = train_mul(tr, feats)
        eps[te] = pred(net, te, feats)
        per_fold.append(rmse_act(eps[te], Ere[te], te))
    win = int(np.sum([rmse_act(eps[i:i+1], Ere[i:i+1], np.array([i])) <
                      rmse_act(eps_b1[i:i+1], Ere[i:i+1], np.array([i])) for i in range(NSEC)]))
    saved[tag] = eps
    grp = {g: dict(win=int(np.sum([rmse_act(eps[i:i+1], Ere[i:i+1], np.array([i])) <
                                   rmse_act(eps_b1[i:i+1], Ere[i:i+1], np.array([i]))
                                   for i in range(NSEC) if groups[i] == g])),
                   n=int(np.sum(groups == g)))
           for g in np.unique(groups)}
    rep[tag] = dict(groups=grp, folds=[float(v) for v in per_fold],
                    fold_mean=float(np.mean(per_fold)),
                    oof_act=rmse_act(eps, Ere, np.arange(NSEC)),
                    oof_r2=r2(Ere[active], eps[active]),
                    win=win, n_feat=int(feats(0).shape[1]))
    print(f"{tag}（{feats(0).shape[1]} 维）：折均值 {rep[tag]['fold_mean']:.4f}，"
          f"OOF 活跃区 {rep[tag]['oof_act']:.4f}，R² {rep[tag]['oof_r2']:.3f}，胜 B1 {win}/45")

base_ref = dict(B1=rmse_act(eps_b1, Ere, np.arange(NSEC)),
                oracle=rmse_act(eps_oracle, Ere, np.arange(NSEC)))
print("参照：B1 %.4f ；oracle %.4f" % (base_ref["B1"], base_ref["oracle"]))
rep["ref"] = {k: float(v) for k, v in base_ref.items()}
rep["alpha"] = alpha
json.dump(rep, open(os.path.join(MS, "feature_ablation.json"), "w"), ensure_ascii=False, indent=2)
np.savez(os.path.join(MS, "feature_ablation_pred.npz"), Ere=Ere, eps_b1=eps_b1,
         eps_oracle=eps_oracle, fold_of=fold_of, groups=groups,
         **{f"eps_{k}": v for k, v in saved.items()})
for tag, r in rep.items():
    if isinstance(r, dict) and "groups" in r:
        print(f"   {tag} 分组胜负：" + "，".join(f"{g} {v['win']}/{v['n']}" for g, v in r["groups"].items()))
print("已保存 feature_ablation.json")
