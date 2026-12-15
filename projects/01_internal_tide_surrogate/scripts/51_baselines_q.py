#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
51_baselines_q.py
在“统一层结 + Q(x) 强迫”重跑出来的 45 条断面上，刷新三档基线：
  B0 零修正（纯线性解）
  B1 全局单系数 α（乘性残差的最简版）
  F2 + 组内 z-score + 共享单模型（A 项里最稳的那一档）
并与“边界入射波强迫”的旧数据集并排比较。
输出：synthetic/multisection/baselines_q.json
"""
import os, json
import numpy as np
import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MS = os.path.join(ROOT, "synthetic", "multisection")
SIG = np.linspace(0.02, 0.98, 50)
OM, FCO = 1.405189028e-04, 1.0e-4

def load(fname):
    d = np.load(os.path.join(MS, fname), allow_pickle=True)
    Ln, eps = d["Ln"], d["eps"]
    out = dict(names=d["names"], groups=d["groups"], Ln=Ln, eps=eps,
               Hn=d["Hn"], sr=d["sr"], amp=d["amp"], Lx=d["Lx"],
               slope_n=d["slope_n"], s_gen=d["s_gen"], s=d["s"],
               sig_pyc=d["sig_pyc"], lgN2=d["lgN2"])
    NX = Ln.shape[1]
    if out["lgN2"].ndim == 2:
        out["lgN2"] = np.repeat(out["lgN2"][:, None, :], NX, axis=1)
    out["Lre"] = Ln.real
    out["Ere"] = eps.real if np.iscomplexobj(eps) else eps
    out["q"] = np.abs(out["Lre"]) * out["Lre"]
    out["active"] = np.abs(out["Ere"]) >= 0.3 * np.abs(out["Ere"]).max(axis=(1, 2))[:, None, None]
    return out

def rmse(a, b): return float(np.sqrt(np.mean((a - b) ** 2)))
def rmse_act(a, b, active): return rmse(a[active], b[active])
def r2(a, b): return float(1 - np.sum((b - a) ** 2) / np.sum((a - a.mean()) ** 2))

def base_feats(D, i):
    NX = D["Lre"].shape[1]
    scl = np.column_stack([D["Hn"][i], D["sr"][i], np.full(NX, np.log10(D["amp"][i])),
                           D["slope_n"][i], np.full(NX, D["sig_pyc"][i]),
                           np.abs(D["s"][i] - D["s_gen"][i]) / D["Lx"][i]])
    return np.concatenate([D["Lre"][i], D["Ln"][i].imag, D["lgN2"][i], scl], axis=1).astype(np.float64)

def gamma_of(D, i):
    n2b = 10 ** D["lgN2"][i][:, -1]
    sc = np.sqrt(np.clip((OM ** 2 - FCO ** 2) / np.maximum(n2b - OM ** 2, 1e-10), 0, None))
    return D["slope_n"][i] / np.maximum(sc, 1e-12)

def f2(D, i):
    lg = np.log10(np.maximum(gamma_of(D, i), 1e-3))
    surf, bot = np.abs(D["Ln"][i][:, 0]), np.abs(D["Ln"][i][:, -1])
    mid = np.abs(D["Ln"][i]).max(axis=1)
    return np.concatenate([base_feats(D, i), np.column_stack([lg, surf, bot, mid])], axis=1)

def run(D, epochs=700, seed=11):
    NSEC = len(D["names"])
    groups = D["groups"]
    X = np.stack([f2(D, i) for i in range(NSEC)])
    q = D["q"]
    fold = np.zeros(NSEC, dtype=int)
    for g in np.unique(groups):
        idx = np.where(groups == g)[0]
        fold[idx] = np.arange(len(idx)) % 5
    qtr = q.reshape(-1); e_tr = D["Ere"].reshape(-1)
    alpha = float((qtr * e_tr).sum() / (qtr ** 2).sum())
    eps_b1 = alpha * q
    qq = (q ** 2).sum(axis=2, keepdims=True)
    eps_orc = ((q * D["Ere"]).sum(axis=2, keepdims=True) / qq) * q
    eps_hat = np.full(D["Ere"].shape, np.nan)
    for k in range(5):
        tr = np.where(fold != k)[0]; te = np.where(fold == k)[0]
        gs = {}
        for g in np.unique(groups):
            sub = tr[groups[tr] == g]
            if len(sub) == 0: continue
            Xg = np.concatenate([X[s] for s in sub])
            gs[g] = (Xg.mean(0), np.maximum(Xg.std(0), 1e-8))
        Xn = X.copy()
        for g, (mu, sd) in gs.items():
            Xn[groups == g] = (X[groups == g] - mu) / sd
        Xs, Qs, Ys = [], [], []
        for i in tr:
            qi = q[i]; qq_ = (qi * qi).sum(axis=1)
            m = qq_ > 1e-6 * qq_.max()
            Xs.append(Xn[i][m]); Qs.append(qi[m]); Ys.append(D["Ere"][i][m])
        Xc = torch.from_numpy(np.concatenate(Xs).astype(np.float32))
        Qc = torch.from_numpy(np.concatenate(Qs).astype(np.float32))
        Yc = torch.from_numpy(np.concatenate(Ys).astype(np.float32))
        torch.manual_seed(seed)
        net = nn.Sequential(nn.Linear(X.shape[-1], 64), nn.ReLU(),
                            nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 1))
        opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-6)
        for _ in range(epochs):
            opt.zero_grad(); nn.MSELoss()(net(Xc) * Qc, Yc).backward(); opt.step()
        net.eval()
        with torch.no_grad():
            for i in te:
                eps_hat[i] = net(torch.from_numpy(Xn[i].astype(np.float32))).numpy() * q[i]
    act = D["active"]
    wins = {}
    for tag, pred in [("F2", eps_hat), ("B1", eps_b1)]:
        wins[tag] = int(np.sum([rmse_act(pred[i:i+1], D["Ere"][i:i+1], act[i:i+1])
                                < rmse_act(eps_b1[i:i+1], D["Ere"][i:i+1], act[i:i+1])
                                for i in range(NSEC)]))
    return dict(alpha=alpha,
                B0=rmse_act(D["Lre"], D["Lre"] + D["Ere"], act),
                B1=rmse_act(D["Lre"] + eps_b1, D["Lre"] + D["Ere"], act),
                F2=rmse_act(D["Lre"] + eps_hat, D["Lre"] + D["Ere"], act),
                oracle=rmse_act(D["Lre"] + eps_orc, D["Lre"] + D["Ere"], act),
                r2_F2=r2(D["Ere"][act], eps_hat[act]),
                r2_B1=r2(D["Ere"][act], eps_b1[act]),
                win_F2=wins["F2"], win_B1=wins["B1"], n=NSEC)

rep = {}
old = load("sections.npz")
new = load("sections_q.npz")
for tag, D in [("波强迫（旧）", old), ("统一层结+Q(x)（新）", new)]:
    r = run(D)
    rep[tag] = {k: (float(v) if isinstance(v, (int, float, np.floating)) else v) for k, v in r.items()}
    print(f"{tag}：B0 {r['B0']:.4f}｜B1 {r['B1']:.4f}（胜 {r['win_B1']}/{r['n']}）｜"
          f"F2 {r['F2']:.4f}（胜 {r['win_F2']}/{r['n']}，R² {r['r2_F2']:.3f}）｜oracle {r['oracle']:.4f}")

json.dump(rep, open(os.path.join(MS, "baselines_q.json"), "w"), ensure_ascii=False, indent=2)
print("已保存 baselines_q.json")
