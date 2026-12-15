#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
45_error_vs_distance.py
把"误差 vs 距生成区距离"分箱，得到可部署的"可用域"结论（对应项目一里
"误差 vs 距最近观测分箱 → 置信分档"的同一套方法）。

用 F2（基础+临界性，乘性残差，45 断面里 40 条胜 B1）的 OOF 预测。
输出：synthetic/multisection/error_vs_distance.json + 图
"""
import os, json
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MS = os.path.join(ROOT, "synthetic", "multisection")
sec = np.load(os.path.join(MS, "sections.npz"), allow_pickle=True)
pred = np.load(os.path.join(MS, "feature_ablation_pred.npz"), allow_pickle=True)

Ln, eps, amp = sec["Ln"], sec["eps"], sec["amp"]
s, s_gen, Lx = sec["s"], sec["s_gen"], sec["Lx"]
Ere = pred["Ere"]; eps_b1 = pred["eps_b1"]; eps_f2 = pred["eps_F2"]
Lre = Ln.real
truth = Lre + Ere
NSEC, NX, NSIG = Lre.shape

act_mask = np.abs(Ere) >= 0.3 * np.abs(Ere).max(axis=(1, 2))[:, None, None]
rel = np.abs(s - np.asarray(s_gen).reshape(-1, 1)) / np.asarray(Lx).reshape(-1, 1)          # 每列到生成区的相对距离（0=最陡处/1=断面端）
print("相对距离范围 %.2f–%.2f，中位 %.2f" % (rel.min(), rel.max(), np.median(rel)))

BINS = [0.0, 0.05, 0.10, 0.20, 0.30, 0.50, 0.70, 1.00]
def rmse(a, b): return float(np.sqrt(np.mean((a - b) ** 2)))

rows = []
for lo, hi in zip(BINS[:-1], BINS[1:]):
    m = (rel >= lo) & (rel < hi)
    if m.sum() < 20:
        rows.append(dict(lo=lo, hi=hi, n=int(m.sum())))
        continue
    r = dict(lo=lo, hi=hi, n=int(m.sum()),
             amp_mean=float(amp.mean()),
             nl_mean=float(np.abs(Ere[m]).mean()),
             frac_act=float(act_mask[m].mean()),

             e_B0=rmse(Lre[m], truth[m]),
             e_B1=rmse(Lre[m] + eps_b1[m], truth[m]),
             e_F2=rmse(Lre[m] + eps_f2[m], truth[m]))
    rows.append(r)

print("\n相对距离   列数   平均|残差|   B0 误差   B1 误差   F2 误差   F2 相对 B0 改善")
for r in rows:
    if "e_B0" not in r:
        print(f"{r['lo']:.2f}-{r['hi']:.2f}  {r['n']:>5}   （样本太少）")
        continue
    print(f"{r['lo']:.2f}-{r['hi']:.2f}  {r['n']:>5}   {r['nl_mean']:.4f}     "
          f"{r['e_B0']:.4f}   {r['e_B1']:.4f}   {r['e_F2']:.4f}   "
          f"{100*(1-r['e_F2']/r['e_B0']):+.1f}%")

# 可用域判据：F2 相对 B0 的改善 ≥ 20% 记"需要残差网络"，< 10% 记"线性已够用"
def need_nn(r):
    return (r.get("e_B0") is not None) and (r["e_F2"] / r["e_B0"] < 0.8)
usable = [r for r in rows if "e_B0" in r and r["e_F2"] / r["e_B0"] > 0.9]
print("\n线性已够用（NN 改善 <10%%）的区间：" +
      "，".join(f"{r['lo']:.2f}-{r['hi']:.2f}" for r in usable) if usable else "无")

json.dump(dict(rel_median=float(np.median(rel)), bins=rows), 
          open(os.path.join(MS, "error_vs_distance.json"), "w"), ensure_ascii=False, indent=2)
np.savez(os.path.join(MS, "error_vs_distance.npz"), rel=rel, Ere=Ere,
         eps_b1=eps_b1, eps_f2=eps_f2, Lre=Lre, truth=truth, amp=amp)
print("已保存 error_vs_distance.json/.npz")

# ---- 门控策略：只在“距生成区 < 0.2L”处启用残差网络 ----
for thr in (0.10, 0.20, 0.30):
    gate = (rel < thr)[:, :, None]
    e_gate = rmse(np.where(gate, Lre + eps_f2, Lre), truth)
    e_f2 = rmse(Lre + eps_f2, truth)
    e_b0 = rmse(Lre, truth)
    print(f"门控 {thr:.2f}L：全场 RMSE {e_gate:.5f}（全程开 F2 {e_f2:.5f}，关闭 {e_b0:.5f}）"
          f" → 相对全程开改善 {100*(1-e_gate/e_f2):+.1f}%")
