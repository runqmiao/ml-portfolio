#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
48_expand_samples.py   （A 的第二步：扩样本 + 验证 F3 相位特征到底有没有信息）
做法：
1. 每条真实断面不再只有一个合成真值，而是 K=4 个“真值实现”——
   沿用 17 脚本的物理形式 ε = λ(x)·σ²·|L|L，但把 λ 的三个参数随机化：
   LAM0 ∈ [0.07, 0.13]、W ∈ [25, 50] km、s_gen 在断面中部 ±10 km 内抖动。
   于是 45 条断面 → 180 个样本，用来检验“换一批非线性强度，结论还成不成立”。
2. 划折按“断面”分组：同一断面的 4 个实现必须同折，否则会把同一批 L 泄漏到测试集。
3. 特征用 F2（基础+临界性）与 F3（再加相位），标准化按地形组（A 第一步里最好的 S2）。
输出：synthetic/multisection/expand_samples.json
"""
import os, json
import numpy as np
import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MS = os.path.join(ROOT, "synthetic", "multisection")
d = np.load(os.path.join(MS, "sections.npz"), allow_pickle=True)
names, groups, Ln, lgN2, Hn, sr, Lx, amp = (
    d["names"], d["groups"], d["Ln"], d["lgN2"], d["Hn"], d["sr"], d["Lx"], d["amp"])
slope_n, sig_pyc, s_all, s_gen = d["slope_n"], d["sig_pyc"], d["s"], d["s_gen"]
NSEC, NX, NSIG = Ln.shape
Lre = Ln.real
q_full = np.abs(Lre) * Lre
SIG = np.linspace(0.02, 0.98, NSIG)
OM, FCO = 1.405189028e-04, 1.0e-4
G = SIG ** 2                                   # 与 17 脚本一致的垂向权重

rng = np.random.default_rng(2026)
K = 4
LAM = rng.uniform(0.07, 0.13, size=(NSEC, K))
WID = rng.uniform(25.0, 50.0, size=(NSEC, K))
SGEN = s_gen[:, None] + rng.uniform(-10.0, 10.0, size=(NSEC, K)) * 1000.0  # km→m（s 为 km 则退回）
# s 的单位：17 脚本里 s 由 X_km 得来，故为单位 km；W_GEN=35 也是 km
SGEN = s_gen[:, None] + rng.uniform(-10.0, 10.0, size=(NSEC, K))

EPS = np.empty((NSEC, K, NX, NSIG))
for i in range(NSEC):
    for k in range(K):
        lam = LAM[i, k] * np.exp(-((s_all[i] - SGEN[i, k]) / WID[i, k]) ** 2)
        EPS[i, k] = (lam[:, None] * G[None, :] * np.abs(Ln[i]) * Ln[i]).real
TRUTH = Lre[:, None] + EPS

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
FEAT = {k: np.stack([v(i) for i in range(NSEC)]) for k, v in FEATS.items()}

# 折号按断面分配（组内轮转），同断面 4 个实现同折
fold_sec = np.zeros(NSEC, dtype=int)
for g in np.unique(groups):
    idx = np.where(groups == g)[0]
    fold_sec[idx] = np.arange(len(idx)) % 5
sample_sec = np.repeat(np.arange(NSEC), K)
sample_k = np.tile(np.arange(K), NSEC)
fold_smp = fold_sec[sample_sec]

def rmse(a, b): return float(np.sqrt(np.mean((a - b) ** 2)))

def stats_group_tr(Xtr, sec_tr):
    out = {}
    for g in np.unique(groups):
        sub = [j for j, s in enumerate(sec_tr) if groups[s] == g]
        if not sub:
            continue
        X = np.concatenate([Xtr[j] for j in sub])
        out[g] = (X.mean(0), np.maximum(X.std(0), 1e-8))
    return out

def build(tag):
    X = FEAT[tag]
    tr_rows, te_rows = [], []
    act_tr, act_te = [], []
    for n in range(NSEC):
        for k in range(K):
            row = n * K + k
            (tr_rows if fold_sec[n] != 0 else te_rows).append(row)

def run(tag, mode="S2", seed=11, epochs=700):
    X = FEAT[tag]
    NF = X.shape[-1]
    eps_hat = np.full((NSEC, K, NX, NSIG), np.nan)
    for kf in range(5):
        sec_te = np.where(fold_sec == kf)[0]
        sec_tr = np.where(fold_sec != kf)[0]
        # 组内标准化（用训练断面的统计量）
        gs = {}
        for g in np.unique(groups):
            sub = sec_tr[groups[sec_tr] == g]
            if len(sub) == 0:
                continue
            Xg = np.concatenate([X[s] for s in sub])
            gs[g] = (Xg.mean(0), np.maximum(Xg.std(0), 1e-8))
        Xn = X.copy()
        for g, (mu, sd) in gs.items():
            Xn[groups == g] = (X[groups == g] - mu) / sd
        Xs, Qs, Ys = [], [], []
        for n in sec_tr:
            q = q_full[n]
            qq = (q * q).sum(axis=1)
            m = qq > 1e-6 * qq.max()
            for k in range(K):
                Xs.append(Xn[n][m]); Qs.append(q[m]); Ys.append(EPS[n, k][m])
        Xc = torch.from_numpy(np.concatenate(Xs).astype(np.float32))
        Qc = torch.from_numpy(np.concatenate(Qs).astype(np.float32))
        Yc = torch.from_numpy(np.concatenate(Ys).astype(np.float32))
        torch.manual_seed(seed)
        net = nn.Sequential(nn.Linear(NF, 64), nn.ReLU(),
                            nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 1))
        opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-6)
        for _ in range(epochs):
            opt.zero_grad(); nn.MSELoss()(net(Xc) * Qc, Yc).backward(); opt.step()
        net.eval()
        with torch.no_grad():
            for n in sec_te:
                for k in range(K):
                    eps_hat[n, k] = net(torch.from_numpy(Xn[n].astype(np.float32))).numpy() * q_full[n]
    return eps_hat

rep = {}
saved_eps = {}
# 每实现的最优单系数（“知道 λ 幅度”的上界）与全局池化单系数（“不知道 λ”的基线）
qm = (q_full ** 2).sum()
alphas = [float((q_full * EPS[:, k]).sum() / qm) for k in range(K)]
alpha_pool = float(np.mean(alphas))
print("每实现的单系数 α：" + "，".join(f"{a:.4f}" for a in alphas) + f"（池化 {alpha_pool:.4f}）")

for tag in ("F2", "F3"):
    eh = run(tag)
    saved_eps[tag] = eh
    r_nn, r_pool, r_orc, win_pool, win_orc, tot = [], [], [], 0, 0, 0
    per_grp = {}
    for k in range(K):
        r_nn.append(rmse(eh[:, k], EPS[:, k]))
        r_pool.append(rmse(alpha_pool * q_full, EPS[:, k]))
        r_orc.append(rmse(alphas[k] * q_full, EPS[:, k]))
    for n in range(NSEC):
        for k in range(K):
            okp = rmse(eh[n, k], EPS[n, k]) < rmse(alpha_pool * q_full[n], EPS[n, k])
            oko = rmse(eh[n, k], EPS[n, k]) < rmse(alphas[k] * q_full[n], EPS[n, k])
            win_pool += int(okp); win_orc += int(oko); tot += 1
            g = groups[n]
            per_grp.setdefault(g, [0, 0]); per_grp[g][0] += int(okp); per_grp[g][1] += 1
    rep[tag] = dict(nn_rmse_mean=float(np.mean(r_nn)), nn_rmse_std=float(np.std(r_nn)),
                    pooled_b1_rmse_mean=float(np.mean(r_pool)),
                    oracle_alpha_rmse_mean=float(np.mean(r_orc)),
                    win_vs_pooled=win_pool, win_vs_oracle_alpha=win_orc, n=tot,
                    groups={g: dict(win=v[0], n=v[1]) for g, v in per_grp.items()})
    print(f"{tag}：NN {np.mean(r_nn):.4f}（±{np.std(r_nn):.4f}）｜池化单系数 {np.mean(r_pool):.4f}"
          f"｜每实现最优单系数 {np.mean(r_orc):.4f}｜胜池化 {win_pool}/{tot}"
          f"｜胜最优单系数 {win_orc}/{tot}")

rep["alphas"] = alphas
rep["alpha_pool"] = alpha_pool
rep["lam_range"] = [float(LAM.min()), float(LAM.max())]
rep["wid_range"] = [float(WID.min()), float(WID.max())]
json.dump(rep, open(os.path.join(MS, "expand_samples.json"), "w"), ensure_ascii=False, indent=2)
np.savez(os.path.join(MS, "expand_samples.npz"), EPS=EPS, TRUTH=TRUTH, LAM=LAM,
         WID=WID, SGEN=SGEN, fold_sec=fold_sec, **{f"eps_{k}": v for k, v in saved_eps.items()})
print("已保存 expand_samples.json / .npz")
