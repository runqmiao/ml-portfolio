#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""34_plot_round11.py — 第 11 轮（3D 频域内潮 PINN）汇总图 2×2 + 数字汇总。"""
import os
import re

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Arial Unicode MS", "Hiragino Sans GB", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
DOC = os.path.join(HERE, "docs")

d3 = np.load(os.path.join(RES, "fd3d_S5_e10_ny8_a15.npz"))
psi = d3["psi"]; kbot3 = d3["kbot3"]; H3 = d3["H3"]
xc = d3["xc"]; zc = d3["zc"]; ny = int(d3["ny"])
NX, NZ = psi.shape[0], psi.shape[1]
m3 = np.zeros((NX, NZ, ny), dtype=bool)
for i in range(1, NX):
    for j in range(ny):
        m3[i, :kbot3[i, j] + 1, j] = True
mean_y = psi.mean(axis=2)
dev = psi - mean_y[:, :, None]

print("3D y-asym frac:", np.linalg.norm(dev[m3]) / np.linalg.norm(psi[m3]))


def load_pred(fn):
    z = np.load(os.path.join(RES, fn))
    p = np.zeros((NX, NZ, ny), dtype=np.complex128)
    ids = z["ids"]
    p[ids[:, 0], ids[:, 1], ids[:, 2]] = z["pred"].astype(np.complex128)
    return p, float(z["rel"])


def stats(p):
    tot = np.linalg.norm((p - psi)[m3]) / np.linalg.norm(psi[m3])
    ps = p.mean(axis=2); ts = mean_y
    ms = m3.mean(axis=2) > 0
    sym = np.linalg.norm((ps - ts)[ms]) / np.linalg.norm(ts[ms])
    pd = p - ps[:, :, None]
    asym = np.linalg.norm((pd - dev)[m3]) / np.linalg.norm(dev[m3])
    return tot, sym, asym


runs = {}
for name, fn in [("ILU 3000", "pinn3d_ilu_fd3d_S5_e10_ny8_a15_masknorm1.npz"),
                 ("ILU 12000", "pinn3d_ilu_ny8_s12000.npz"),
                 ("exact 4000", "pinn3d_exact_ny8_s4000.npz")]:
    if os.path.exists(os.path.join(RES, fn)):
        p, rel = load_pred(fn)
        s = stats(p)
        runs[name] = (p, s)
        print(name, "rel(npz) %.4f  tot %.4f sym %.4f asym %.4f" % (rel, *s))


def parse_log(fn):
    st, rl = [], []
    for ln in open(os.path.join(RES, fn), errors="ignore"):
        mm = re.search(r"\[\s*(\d+)\]\s+.*relL2=([0-9.]+)", ln)
        if mm:
            st.append(int(mm.group(1))); rl.append(float(mm.group(2)))
    return np.array(st), np.array(rl)


fig, axs = plt.subplots(2, 2, figsize=(12.5, 9))

# (a) 非对称部分 Re(ψ−ψ̄_y) 在 j=0 剖面
ax = axs[0, 0]
f0 = np.where(m3[:, :, 0], dev[:, :, 0].real, np.nan).T
im = ax.pcolormesh(xc / 1000.0, zc, f0, shading="nearest", cmap="RdBu_r")
ax.set_title("(a) 3D 解沿 y 的非对称部分 Re(ψ−ψ̄)  (j=0 剖面)")
ax.set_xlabel("x (km)"); ax.set_ylabel("z (m)")
plt.colorbar(im, ax=ax, fraction=0.043, pad=0.03)

# (b) 沿 y 剖面：不对称最大点
i0, k0, _ = np.unravel_index(np.argmax(np.abs(dev) * m3), dev.shape)
ax = axs[0, 1]
ax.plot(np.arange(ny), np.abs(psi[i0, k0, :]), "o-", label="3D FD 真值")
ax.plot(np.arange(ny), np.full(ny, np.abs(mean_y[i0, k0])), "--", label="y 平均")
if "ILU 12000" in runs:
    ax.plot(np.arange(ny), np.abs(runs["ILU 12000"][0][i0, k0, :]), "s-", label="PINN ILU 12000")
ax.set_title(f"(b) 沿 y 剖面 (i={i0}, k={k0}): |ψ| vs j")
ax.set_xlabel("y 列号 j (Ly=8dx=20.0 km)"); ax.set_ylabel("|ψ|")
ax.legend(fontsize=8); ax.grid(alpha=0.3)

# (c) relL2 曲线
ax = axs[1, 0]
for name, fn, c in [("3D ILU", "pinn3d_ilu_ny8_s12000.log", "tab:blue"),
                    ("3D exact", "pinn3d_exact_ny8_s4000.log", "tab:orange")]:
    if os.path.exists(os.path.join(RES, fn)):
        st, rl = parse_log(fn)
        ax.plot(st, rl, c=c, label=f"{name} (final {rl[-1]:.4f})")
ax.axhline(0.05, ls=":", c="gray")
ax.set_title("(c) 3D PINN relL2 vs steps")
ax.set_xlabel("step"); ax.set_ylabel("relL2")
ax.legend(fontsize=8); ax.grid(alpha=0.3)

# (d) 分组柱状：总场 / 对称 / 非对称
ax = axs[1, 1]
names = [n for n in ["ILU 3000", "ILU 12000", "exact 4000"] if n in runs]
x = np.arange(len(names)); w = 0.26
for k, (lab, key) in enumerate([("总场", 0), ("y 对称部分", 1), ("y 非对称部分", 2)]):
    vals = [runs[n][1][key] for n in names]
    ax.bar(x + (k - 1) * w, vals, w, label=lab)
ax.axhline(0.05, ls=":", c="gray")
ax.set_xticks(x); ax.set_xticklabels(names)
ax.set_title("(d) 3D PINN 误差分解 (relL2)")
ax.legend(fontsize=8); ax.grid(axis="y", alpha=0.3)

plt.tight_layout()
out = os.path.join(DOC, "fig_damped_round11.png")
plt.savefig(out, dpi=140)
print("saved", out)