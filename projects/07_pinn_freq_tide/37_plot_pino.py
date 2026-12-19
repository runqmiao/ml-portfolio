#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""37_plot_pino.py — 路线 B pilot 汇总图（docs/fig_routeB_pino.png，2×2）。

数据: results/pino_{data,pino}_f{0..4}_s1200_w12.npz / .pt，results/b_dataset_e10.npz
(a) 逐断面留出误差：基线（粗网格插值）vs UNet（data-only / PINO）散点
(b) 例：fold0 留出断面 S3 的误差幅值 |ψ̂−ψ|：基线 vs PINO（同一色标）
(c) 5 折平均 test relL2 vs 训练步
(d) 25 断面留出平均/中位 relL2 柱状：baseline / data-only / PINO
"""
import os
import importlib.util

import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

plt.rcParams["font.sans-serif"] = ["Arial Unicode MS", "Hiragino Sans GB", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
DOCS = os.path.join(HERE, "docs")
NX, NZ = 83, 200


def load_mod():
    spec = importlib.util.spec_from_file_location("m36", os.path.join(HERE, "36_pino_unet.py"))
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


def build_X(d):
    NS = d["fine"].shape[0]
    H = d["H"]; xc = d["xc"]; zc = d["zc"]
    coarse = d["coarse_interp"].astype(np.complex128)
    wet = d["wet"].astype(bool)
    X = np.zeros((NS, 6, NX, NZ), dtype=np.float32)
    for i in range(NS):
        hh = (H[i] / H[i].max()).astype(np.float32)
        zz = (zc[i] / H[i].max()).astype(np.float32)
        xx = ((xc[i] - xc[i][0]) / (xc[i][-1] - xc[i][0])).astype(np.float32)
        X[i, 0] = coarse[i].real; X[i, 1] = coarse[i].imag
        X[i, 2] = wet[i]; X[i, 3] = hh[:, None]; X[i, 4] = zz[None, :]; X[i, 5] = xx[:, None]
    return X


def predict(net, sec_i, X, d):
    wet = d["wet"][sec_i].astype(bool)
    coarse = d["coarse_interp"][sec_i].astype(np.complex128)
    x = torch.tensor(X[sec_i:sec_i + 1])
    x = F.pad(x, (0, 0, 0, 88 - NX))
    with torch.no_grad():
        out = net(x)[0, :, :NX, :].numpy()
    return (coarse + (out[0] + 1j * out[1])) * wet


def main():
    d = np.load(os.path.join(RES, "b_dataset_e10.npz"))
    secs = [str(s) for s in d["secs"]]
    fine = d["fine"].astype(np.complex128)
    coarse = d["coarse_interp"].astype(np.complex128)
    wet = d["wet"].astype(bool)
    NS = len(secs)
    den = np.array([np.sqrt(np.sum(np.abs(fine[i] * wet[i]) ** 2)) for i in range(NS)])

    res = {"data": {}, "pino": {}}
    for mode in ("data", "pino"):
        for f in range(5):
            z = np.load(os.path.join(RES, f"pino_{mode}_f{f}_s1200_w12.npz"))
            res[mode][f] = dict(ti=list(z["test_idx"]), rp=z["rel_pred"], rb=z["rel_base"], hist=z["hist"])

    base_all = np.zeros(NS); data_all = np.zeros(NS); pino_all = np.zeros(NS)
    for f in range(5):
        ti = res["data"][f]["ti"]
        base_all[ti] = res["data"][f]["rb"]
        data_all[ti] = res["data"][f]["rp"]
        ti2 = res["pino"][f]["ti"]
        assert ti2 == ti
        pino_all[ti2] = res["pino"][f]["rp"]

    print("base mean %.4f  data mean %.4f  pino mean %.4f" % (base_all.mean(), data_all.mean(), pino_all.mean()))
    print("base median %.4f data med %.4f pino med %.4f" % (np.median(base_all), np.median(data_all), np.median(pino_all)))
    for i in range(NS):
        print(f"  {i:2d} {secs[i]:10s} base {base_all[i]:.4f} data {data_all[i]:.4f} pino {pino_all[i]:.4f}")

    fig = plt.figure(figsize=(13, 10))
    gs = GridSpec(2, 2, figure=fig, hspace=0.32, wspace=0.25)

    # (a) 散点
    a = fig.add_subplot(gs[0, 0])
    a.plot([0, 0.2], [0, 0.2], "k--", lw=1, alpha=0.5)
    a.scatter(base_all, data_all, s=46, c="#1f77b4", label="UNet data-only")
    a.scatter(base_all, pino_all, s=46, c="#d62728", marker="^", label="UNet + PDE 残差 (PINO, λ=3e-4)")
    a.set_xlabel("基线 relL2（粗网格 FD 插值到细网格）")
    a.set_ylabel("留出断面预测 relL2")
    a.set_title("(a) 25 个留出断面：基线 vs 预测（对角线=无改进）")
    a.grid(alpha=0.3); a.legend(fontsize=9)
    a.set_xlim(0.04, 0.2); a.set_ylim(0.04, 0.2)

    # (b) 例：fold0 留出断面（优先 S3）误差幅值
    f0 = res["pino"][0]
    cand = [s for s in f0["ti"] if secs[s] == "S3"]
    si = cand[0] if cand else f0["ti"][0]
    m36 = load_mod()
    X = build_X(d)
    nets = {}
    for mode in ("data", "pino"):
        net = m36.UNet(6, 2, 12)
        net.load_state_dict(torch.load(os.path.join(RES, f"pino_{mode}_f0_s1200_w12.pt"), map_location="cpu"))
        net.eval(); nets[mode] = net
    preds = {m: predict(nets[m], si, X, d) for m in ("data", "pino")}
    r_data = float(np.sqrt(np.sum(np.abs((preds["data"] - fine[si]) * wet[si]) ** 2)) / den[si])
    r_pino = float(np.sqrt(np.sum(np.abs((preds["pino"] - fine[si]) * wet[si]) ** 2)) / den[si])
    print("example", secs[si], "base %.4f data %.4f pino %.4f" % (base_all[si], r_data, r_pino))
    xc = d["xc"][si]; zc = d["zc"][si]; H = d["H"][si]
    err_b = np.abs(coarse[si] - fine[si]) * wet[si]
    err_p = np.abs(preds["pino"] - fine[si]) * wet[si]
    vmax = np.percentile(err_b[err_b > 0], 99.5)
    gsub = gs[0, 1].subgridspec(1, 2, wspace=0.12)
    a1 = fig.add_subplot(gsub[0, 0]); a2 = fig.add_subplot(gsub[0, 1])
    for aa, fld, ttl in [(a1, err_b, f"基线  relL2={base_all[si]:.4f}"),
                         (a2, err_p, f"PINO  relL2={r_pino:.4f}")]:
        pc = aa.pcolormesh(xc / 1000.0, zc, fld.T, shading="nearest", cmap="magma", vmin=0, vmax=vmax)
        aa.set_ylim(float(zc.min()), 0.0)
        aa.set_title(ttl, fontsize=9); aa.set_xlabel("x (km)")
    a2.tick_params(labelleft=False)
    a1.set_ylabel("z (m)")
    cb = fig.colorbar(pc, ax=[a1, a2], shrink=0.85); cb.set_label("|ψ̂−ψ|")
    a1.text(-0.18, 1.14, f"(b) 留出断面 {secs[si]} 的误差幅值 |ψ̂−ψ|（fold0，data {r_data:.4f}）", transform=a1.transAxes,
            fontsize=11, fontweight="bold")

    # (c) 曲线
    c = fig.add_subplot(gs[1, 0])
    for mode, col, ls in [("data", "#1f77b4", "-"), ("pino", "#d62728", "--")]:
        hs = [res[mode][f]["hist"] for f in range(5)]
        steps = hs[0][:, 0]
        vals = np.array([h[:, 2] for h in hs])
        for k in range(5):
            c.plot(steps, vals[k], color=col, lw=0.7, alpha=0.3)
        c.plot(steps, vals.mean(0), color=col, ls=ls, lw=2, label=f"{mode} 5 折均值")
    c.set_xlabel("step"); c.set_ylabel("test relL2（5 折平均）")
    c.set_title("(c) 留出断面 relL2 vs 训练步")
    c.grid(alpha=0.3); c.legend(fontsize=9)

    # (d) 柱状
    e = fig.add_subplot(gs[1, 1])
    names = ["粗插值基线", "UNet data-only", "UNet + PDE (PINO)"]
    means = [base_all.mean(), data_all.mean(), pino_all.mean()]
    meds = [np.median(base_all), np.median(data_all), np.median(pino_all)]
    xs = np.arange(3)
    e.bar(xs - 0.18, means, width=0.36, color="#7f7f7f", label="mean")
    e.bar(xs + 0.18, meds, width=0.36, color="#2ca02c", label="median")
    for i, v in enumerate(means):
        e.text(i - 0.18, v + 0.002, f"{v:.4f}", ha="center", fontsize=9)
    for i, v in enumerate(meds):
        e.text(i + 0.18, v + 0.002, f"{v:.4f}", ha="center", fontsize=9)
    e.set_xticks(xs); e.set_xticklabels(names)
    e.set_ylabel("留出 relL2（25 断面）")
    e.set_title("(d) 25 个留出断面的平均/中位误差")
    e.legend(fontsize=9); e.grid(alpha=0.3, axis="y")

    out = os.path.join(DOCS, "fig_routeB_pino.png")
    fig.savefig(out, dpi=140, bbox_inches="tight")
    print("saved", out)


if __name__ == "__main__":
    main()