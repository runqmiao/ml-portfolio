#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
53_criticality_gating.py
把“非线性只发生在近临界坡度区 + 浅化区”变成硬约束，检验是否比“按距离门控”更好。
数据：旧的边界入射波数据集（这一版真值里残差可学，适合比较“怎么学”）。

四种做法（输出空间都固定为乘性残差，5 折留断面，组内 z-score）：
  E1 基线 F2（无门控、无加权）
  E2 加权损失：近临界（|log10 γ| 小）与浅化带（H/Hmax 小）加权
  E3 特征扩展：加 γ 邻域最大、到最近近临界点的距离、H/Hmax
  E4 事后门控：只在 近临界 ∪ 浅化带 保留修正，其余置零
  E5 事后门控：只在 距生成区 < 0.2L 保留修正（B 项的结论，做对照）
输出：synthetic/multisection/criticality_gating.json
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
Lre, Ere = Ln.real, eps.real
q_full = np.abs(Lre) * Lre
active = np.abs(Ere) >= 0.3 * np.abs(Ere).max(axis=(1, 2))[:, None, None]
OM, FCO = 1.405189028e-04, 1.0e-4
SIG = np.linspace(0.02, 0.98, NSIG)

def rmse(a, b): return float(np.sqrt(np.mean((a - b) ** 2)))
def rmse_act(a, b, idx): return rmse(a[active[idx]], b[active[idx]])
def r2(a, b): return float(1 - np.sum((b - a) ** 2) / np.sum((a - a.mean()) ** 2))

# --- 临界性 γ 与浅化带 ---
def gamma(i):
    n2b = 10 ** lgN2[i][:, -1]
    sc = np.sqrt(np.clip((OM ** 2 - FCO ** 2) / np.maximum(n2b - OM ** 2, 1e-10), 0, None))
    return slope_n[i] / np.maximum(sc, 1e-12)

GAM = np.stack([gamma(i) for i in range(NSEC)])          # (NSEC, NX)
lgG = np.log10(np.maximum(GAM, 1e-3))
near_crit = np.abs(lgG) <= np.abs(np.log10(1.6))            # γ ∈ [0.63, 1.6]（严格）
near_wide = np.abs(lgG) <= 0.30                             # γ ∈ [0.5, 2.0]（宽松）
shoal = Hn <= 0.30                                       # 浅化带（相对水深 < 0.3）

def base(i):
    scl = np.column_stack([Hn[i], sr[i], np.full(NX, np.log10(amp[i])),
                           slope_n[i], sig_pyc[i],
                           np.abs(s_all[i] - s_gen[i]) / Lx[i]])
    return np.concatenate([Lre[i], Ln[i].imag, lgN2[i], scl], axis=1).astype(np.float64)

def f2(i):
    surf, bot = np.abs(Ln[i][:, 0]), np.abs(Ln[i][:, -1])
    mid = np.abs(Ln[i]).max(axis=1)
    return np.concatenate([base(i), np.column_stack([lgG[i], surf, bot, mid])], axis=1)

def f3c(i):
    """在 F2 上加三个“空间位置”特征：γ 邻域最大、到最近近临界点的距离、H/Hmax"""
    gm = GAM[i]
    k = 5
    gmax = np.array([gm[max(0, j - k):min(NX, j + k + 1)].max() for j in range(NX)])
    nc = np.where(near_crit[i])[0]
    dc = (np.min(np.abs(np.arange(NX)[:, None] - nc[None, :]), axis=1) / NX
          if nc.size else np.ones(NX))
    return np.concatenate([f2(i), np.column_stack([np.log10(np.maximum(gmax, 1e-3)), dc, Hn[i]])],
                          axis=1).astype(np.float64)

FEATS = {"E1_F2": f2, "E2_F2w": f2, "E3_F3c": f3c, "E4_F2": f2, "E5_F2": f2, "E6x_F2": f2}
FEA = {k: np.stack([v(i) for i in range(NSEC)]) for k, v in FEATS.items()}

fold = np.zeros(NSEC, dtype=int)
for g in np.unique(groups):
    idx = np.where(groups == g)[0]
    fold[idx] = np.arange(len(idx)) % 5

qtr = q_full.reshape(-1)
alpha = float((qtr * Ere.reshape(-1)).sum() / (qtr ** 2).sum())
eps_b1 = alpha * q_full
qq = (q_full ** 2).sum(axis=2, keepdims=True)
eps_or = ((q_full * Ere).sum(axis=2, keepdims=True) / qq) * q_full

def run(tag, weight=None, gate=None, epochs=700, seed=11):
    X = FEA[tag]
    eps_hat = np.full(Ere.shape, np.nan)
    for k in range(5):
        tr = np.where(fold != k)[0]; te = np.where(fold == k)[0]
        gs = {}
        for g in np.unique(groups):
            sub = tr[groups[tr] == g]
            Xg = np.concatenate([X[s] for s in sub])
            gs[g] = (Xg.mean(0), np.maximum(Xg.std(0), 1e-2))
        Xn = X.copy()
        for g, (mu, sd) in gs.items():
            Xn[groups == g] = (X[groups == g] - mu) / sd
        Xs, Qs, Ys, Ws = [], [], [], []
        for i in tr:
            qi = q_full[i]; qq_ = (qi * qi).sum(axis=1)
            m = qq_ > 1e-6 * qq_.max()
            Xs.append(Xn[i][m]); Qs.append(qi[m]); Ys.append(Ere[i][m])
            Ws.append(np.ones(Ere[i][m].shape) if weight is None else weight[i][m])
        Xc = torch.from_numpy(np.concatenate(Xs).astype(np.float32))
        Qc = torch.from_numpy(np.concatenate(Qs).astype(np.float32))
        Yc = torch.from_numpy(np.concatenate(Ys).astype(np.float32))
        Wc = torch.from_numpy(np.concatenate(Ws).astype(np.float32))
        torch.manual_seed(seed)
        net = nn.Sequential(nn.Linear(X.shape[-1], 64), nn.ReLU(),
                            nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 1))
        opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-6)
        for _ in range(epochs):
            opt.zero_grad()
            res = net(Xc) * Qc - Yc
            loss = (Wc * res * res).mean()
            loss.backward(); opt.step()
        net.eval()
        with torch.no_grad():
            for i in te:
                eps_hat[i] = net(torch.from_numpy(Xn[i].astype(np.float32))).numpy() * q_full[i]
    if gate is not None:
        eps_hat = eps_hat * gate[:, :, None]
    win = int(np.sum([rmse_act(eps_hat[i:i+1], Ere[i:i+1], np.array([i])) <
                      rmse_act(eps_b1[i:i+1], Ere[i:i+1], np.array([i])) for i in range(NSEC)]))
    grp = {g: int(np.sum([rmse_act(eps_hat[i:i+1], Ere[i:i+1], np.array([i])) <
                          rmse_act(eps_b1[i:i+1], Ere[i:i+1], np.array([i]))
                          for i in range(NSEC) if groups[i] == g])) for g in np.unique(groups)}
    return dict(oof_act=rmse_act(eps_hat, Ere, np.arange(NSEC)),
                oof_global=rmse(eps_hat, Ere),
                r2=r2(Ere[active], eps_hat[active]), win=win, groups=grp, eps=eps_hat)

# 加权：近临界 ×2.5，浅化带 ×1.5
W = np.ones((NSEC, NX, NSIG))
W += 1.5 * near_crit[:, :, None]
W += 0.5 * shoal[:, :, None]
# 门控：近临界 ∪ 浅化带
rel = np.abs(s_all - s_gen[:, None]) / Lx[:, None]
GATE_CRIT = (near_crit | shoal).astype(float)
GATE_WIDE = (near_wide | shoal | (rel < 0.20)).astype(float)
GATE_DIST = (rel < 0.20).astype(float)

res, saved = {}, {}
for tag, kw, label in [
    ("E1_F2", {}, "E1 基线 F2（无门控）"),
    ("E2_F2w", dict(weight=W), "E2 临界/浅化加权损失"),
    ("E3_F3c", {}, "E3 F2 + 位置特征"),
    ("E4_F2", dict(gate=GATE_CRIT), "E4 事后门控：近临界∪浅化"),
    ("E5_F2", dict(gate=GATE_DIST), "E5 事后门控：距生成区 0.2L"),
    ("E6x_F2", dict(gate=GATE_WIDE), "E6 事后门控：宽松临界 ∪ 浅化 ∪ 0.2L"),
]:
    r = run(tag, **kw)
    saved[label] = r.pop("eps")
    res[label] = r
    print(f"{label}：活跃区 {r['oof_act']:.4f}，全场 {r['oof_global']:.5f}，"
          f"R² {r['r2']:.3f}，胜 B1 {r['win']}/45")
    print("      分组 " + "，".join(f"{g} {v}" for g, v in r["groups"].items()))

res["ref"] = dict(B1=rmse_act(eps_b1, Ere, np.arange(NSEC)), alpha=alpha,
                  oracle=rmse_act(eps_or, Ere, np.arange(NSEC)),
                  near_crit_frac=float(near_crit.mean()), near_wide_frac=float(near_wide.mean()),
                  shoal_frac=float(shoal.mean()))
print("参照：B1 %.4f，oracle %.4f；近临界列占 %.1f%%，浅化带列占 %.1f%%" %
      (res["ref"]["B1"], res["ref"]["oracle"],
       100 * res["ref"]["near_crit_frac"], 100 * res["ref"]["shoal_frac"]))
print("宽松近临界（γ 0.5–2.0）列占 %.1f%%" % (100 * res["ref"]["near_wide_frac"]))
json.dump(res, open(os.path.join(MS, "criticality_gating.json"), "w"), ensure_ascii=False, indent=2)
np.savez(os.path.join(MS, "criticality_gating.npz"), Ere=Ere, eps_b1=eps_b1, eps_oracle=eps_or,
         near_crit=near_crit.astype(np.int8), shoal=shoal.astype(np.int8),
         gamma=GAM, **{k.replace(" ", "_"): v for k, v in saved.items()})
print("已保存 criticality_gating.json")
