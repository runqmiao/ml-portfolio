#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
47_group_standardize.py   （A 的第一步：按地形组标准化）
输出空间固定为乘性残差（α·|L|L），只改“特征怎么进网络”：
  S0 原样（无标准化，等于脚本 44 的复现基线）
  S1 全局 z-score（用训练折统计量）
  S2 组内 z-score（R/L/S/T 各自一组统计量，仍是单模型）
  S3 组内 z-score + 组专属模型（4 个网络，各自只吃本组断面）
特征取 F2（最稳的那档）与 F3（相位特征，上一轮“好看但脆”的那档）。
输出：synthetic/multisection/group_standardize.json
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
q_full = np.abs(Lre) * Lre
active = np.abs(Ere) >= 0.3 * np.abs(Ere).max(axis=(1, 2))[:, None, None]

def rmse(a, b): return float(np.sqrt(np.mean((a - b) ** 2)))
def rmse_act(a, b, idx): return rmse(a[active[idx]], b[active[idx]])
def r2(a, b): return float(1 - np.sum((b - a) ** 2) / np.sum((a - a.mean()) ** 2))

OM, FCO = 1.405189028e-04, 1.0e-4
SIG = np.linspace(0.02, 0.98, NSIG)

def base(i):
    scl = np.column_stack([Hn[i], sr[i], np.full(NX, np.log10(amp[i])),
                           slope_n[i], sig_pyc[i],
                           np.abs(s_all[i] - s_gen[i]) / Lx[i]])
    return np.concatenate([Lre[i], Ln[i].imag, lgN2[i], scl], axis=1).astype(np.float64)

def gamma_of(i):
    n2b = 10 ** lgN2[i][:, -1]
    sc = np.sqrt(np.clip((OM ** 2 - FCO ** 2) / np.maximum(n2b - OM ** 2, 1e-10), 0, None))
    return slope_n[i] / np.maximum(sc, 1e-12)

def f2(i):
    lg = np.log10(np.maximum(gamma_of(i), 1e-3))
    surf, bot = np.abs(Ln[i][:, 0]), np.abs(Ln[i][:, -1])
    mid = np.abs(Ln[i]).max(axis=1)
    return np.concatenate([base(i), np.column_stack([lg, surf, bot, mid])], axis=1)

def f3(i):
    a2 = np.abs(Ln[i]) ** 2
    w = a2 / np.maximum(a2.sum(axis=1, keepdims=True), 1e-12)
    sc = (w * SIG[None, :]).sum(axis=1)
    sp = np.sqrt(np.maximum((w * (SIG[None, :] - sc[:, None]) ** 2).sum(axis=1), 0))
    en = np.log10(np.maximum(a2.sum(axis=1) * (SIG[1] - SIG[0]), 1e-12))
    ipk = np.abs(Ln[i]).argmax(axis=1)
    ph_pk = np.angle(Ln[i][np.arange(NX), ipk])
    ph_bt = np.angle(Ln[i][:, -1])
    return np.concatenate([f2(i), np.column_stack([sc, sp, en,
                                                   np.sin(ph_pk), np.cos(ph_pk),
                                                   np.sin(ph_bt), np.cos(ph_bt)])], axis=1)

FEATS = {"F2": f2, "F3": f3}
FEAT_CACHE = {k: np.stack([v(i) for i in range(NSEC)]) for k, v in FEATS.items()}

fold_of = np.zeros(NSEC, dtype=int)
for g in np.unique(groups):
    idx = np.where(groups == g)[0]
    fold_of[idx] = np.arange(len(idx)) % 5

q_tr = q_full.reshape(-1)
alpha = float((q_tr * Ere.reshape(-1)).sum() / (q_tr ** 2).sum())
eps_b1 = alpha * q_full
qq = (q_full ** 2).sum(axis=2, keepdims=True)
eps_oracle = ((q_full * Ere).sum(axis=2, keepdims=True) / qq) * q_full

def make_net(nf, seed=11):
    torch.manual_seed(seed)
    return nn.Sequential(nn.Linear(nf, 64), nn.ReLU(),
                         nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 1))

def stack(idx, Xall, y_key=True):
    Xs, Qs, Ys = [], [], []
    for i in idx:
        x, q = Xall[i], q_full[i]
        qq_ = (q * q).sum(axis=1)
        m = qq_ > 1e-6 * qq_.max()
        Xs.append(x[m]); Qs.append(q[m]); Ys.append(Ere[i][m])
    return np.concatenate(Xs), np.concatenate(Qs), np.concatenate(Ys)

def fit(tr, Xall, seed=11, epochs=600):
    nf = Xall[0].shape[1]
    net = make_net(nf, seed)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-6)
    X, Q, Y = stack(tr, Xall)
    X = torch.from_numpy(np.asarray(X, dtype=np.float32))
    Q = torch.from_numpy(np.asarray(Q, dtype=np.float32))
    Y = torch.from_numpy(np.asarray(Y, dtype=np.float32))
    for _ in range(epochs):
        opt.zero_grad(); nn.MSELoss()(net(X) * Q, Y).backward(); opt.step()
    net.eval(); return net

def predict(net, idx, Xall):
    out = []
    with torch.no_grad():
        for i in idx:
            out.append(net(torch.from_numpy(np.asarray(Xall[i], dtype=np.float32))).numpy().astype(np.float64) * q_full[i])
    return np.stack(out)

def zscore_apply(Xall, stats, idx):
    """stats: (mu, sd)；只对 idx 行做变换"""
    mu, sd = stats
    return {i: (Xall[i] - mu) / sd for i in idx}

def stats_global(Xall, tr):
    X = np.concatenate([Xall[i] for i in tr])
    return X.mean(0), np.maximum(X.std(0), 1e-8)

def stats_group(Xall, tr):
    out = {}
    for g in np.unique(groups):
        sub = [i for i in tr if groups[i] == g]
        X = np.concatenate([Xall[i] for i in sub])
        out[g] = (X.mean(0), np.maximum(X.std(0), 1e-8))
    return out

def run(tag_feat, mode):
    Xall = FEAT_CACHE[tag_feat]
    eps_hat = np.full(Ere.shape, np.nan)
    for k in range(5):
        tr = np.where(fold_of != k)[0]; te = np.where(fold_of == k)[0]
        if mode == "S0":
            Xtr, Xte = Xall, Xall
            net = fit(tr, Xtr if isinstance(Xtr, np.ndarray) else Xtr)
            eps_hat[te] = predict(net, te, Xte if isinstance(Xte, np.ndarray) else Xte)
        elif mode == "S1":
            mu, sd = stats_global(Xall, tr)
            Xn = (Xall - mu) / sd
            net = fit(tr, Xn)
            eps_hat[te] = predict(net, te, Xn)
        elif mode == "S2":
            gs = stats_group(Xall, tr)
            Xn = Xall.copy()
            for g, (mu, sd) in gs.items():
                idx = np.where(groups == g)[0]
                Xn[idx] = (Xall[idx] - mu) / sd
            net = fit(tr, Xn)
            eps_hat[te] = predict(net, te, Xn)
        elif mode == "S3":
            gs = stats_group(Xall, tr)
            for g in np.unique(groups):
                tr_g = [i for i in tr if groups[i] == g]
                te_g = [i for i in te if groups[i] == g]
                if len(te_g) == 0:
                    continue
                mu, sd = gs[g]
                Xn_g = (Xall - mu) / sd
                net = fit(tr_g, Xn_g, seed=11)
                eps_hat[te_g] = predict(net, te_g, Xn_g)
    win = int(np.sum([rmse_act(eps_hat[i:i+1], Ere[i:i+1], np.array([i])) <
                      rmse_act(eps_b1[i:i+1], Ere[i:i+1], np.array([i])) for i in range(NSEC)]))
    grp = {g: int(np.sum([rmse_act(eps_hat[i:i+1], Ere[i:i+1], np.array([i])) <
                          rmse_act(eps_b1[i:i+1], Ere[i:i+1], np.array([i]))
                          for i in range(NSEC) if groups[i] == g])) for g in np.unique(groups)}
    return dict(mode=mode, feat=tag_feat, oof_act=rmse_act(eps_hat, Ere, np.arange(NSEC)),
                oof_r2=r2(Ere[active], eps_hat[active]), win=win, groups=grp,
                eps=eps_hat)

res, saved = {}, {}
for f in ("F2", "F3"):
    for m in ("S0", "S1", "S2", "S3"):
        r = run(f, m)
        saved[f"{f}_{m}"] = r.pop("eps")
        res[f"{f}_{m}"] = r
        print(f"{f} {m}：活跃区 {r['oof_act']:.4f}，R² {r['oof_r2']:.3f}，胜 B1 {r['win']}/45，"
              f"分组 " + "，".join(f"{g} {v}" for g, v in r["groups"].items()))

ref = dict(B1=rmse_act(eps_b1, Ere, np.arange(NSEC)),
           oracle=rmse_act(eps_oracle, Ere, np.arange(NSEC)), alpha=alpha)
res["ref"] = ref
print("参照：B1 %.4f，oracle %.4f" % (ref["B1"], ref["oracle"]))
json.dump(res, open(os.path.join(MS, "group_standardize.json"), "w"), ensure_ascii=False, indent=2)
np.savez(os.path.join(MS, "group_standardize_pred.npz"), Ere=Ere, eps_b1=eps_b1,
         eps_oracle=eps_oracle, fold_of=fold_of, groups=groups, **saved)
print("已保存 group_standardize.json")
