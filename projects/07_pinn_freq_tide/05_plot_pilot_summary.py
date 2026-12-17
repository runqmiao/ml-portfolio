#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""05_plot_pilot_summary.py — 路线 A pilot 汇总图（2x3）。

图源：results/fd_rad_S7.npz, pinn_env_s7.npz, pinn_rad_test.npz,
      pinn_flat_sanity.npz, pinn_env_flat.npz，以及训练日志里打印的 relL2 序列。
输出：docs/fig_routeA_pilot.png
"""
import os
import numpy as np
import scipy.linalg as eigh_mod
from scipy.linalg import eigh
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.sans-serif"] = ["Arial Unicode MS", "PingFang HK", "Heiti TC"]
plt.rcParams["axes.unicode_minus"] = False

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
DOC = os.path.join(HERE, "docs")

d = np.load(os.path.join(RES, "fd_rad_S7.npz"))
xc, zc, H, wet = d["xc"], d["zc"], d["H"], d["wet"]
psi_fd = d["psi"].copy(); psi_fd[~wet] = np.nan
NX, NZ = psi_fd.shape

p = np.load(os.path.join(RES, "pinn_env_s7.npz"))
ii, kk = p["ii"], p["kk"]
P = np.full((NX, NZ), np.nan + 1j * np.nan)
P[ii, kk] = p["pred"]

fig, ax = plt.subplots(2, 3, figsize=(17, 9))

# ---- (1) FD |psi| ----
for a, A, t in [(ax[0, 0], np.abs(psi_fd), "FD 参考解 |Psi|（辐射边界）"),
                (ax[0, 1], np.abs(P), "包络 PINN |Psi|（4000 步，relL2=0.78）"),
                (ax[0, 2], np.abs(P) - np.abs(psi_fd), "|PINN| - |FD|")]:
    im = a.pcolormesh(xc / 1e3, zc, A.T, shading="auto")
    a.set_title(t); a.set_xlabel("x (km)"); a.set_ylabel("z (m)")
    plt.colorbar(im, ax=a)
    a.plot(xc / 1e3, -H, "k-", lw=1.0)

# ---- (4) S7 relL2 曲线 ----
a = ax[1, 0]
s_rad = np.array([0, 500, 1000, 1500, 1999])
v_rad = np.array([1.0003, 1.0424, 1.0495, 1.0522, 1.0526])
s_env = np.arange(0, 4001, 500)
v_env = np.array([1.0001, 0.7360, 0.7371, 0.7417, 0.7500, 0.7619, 0.7721, 0.7774, 0.7783])
a.plot(s_rad, v_rad, "o-", label="复振幅 PINN（实值初版，无相位因子）")
a.plot(s_env, v_env, "s-", label="相位包络 PINN（WKB 相位因子化）")
a.plot([6000], [1.482], "r*", ms=13, label="实值全 Dirichlet PINN（6000 步）")
a.set_xlabel("Adam 步数"); a.set_ylabel("relL2 vs FD")
a.set_title("S7：PINN 相对误差不降"); a.legend(fontsize=8); a.grid(alpha=.3)

# ---- (5) 平板 sanity ----
a = ax[1, 1]
a.plot([0, 250, 500, 750, 1000, 1250, 1500],
       [0.9879, 1.0579, 1.0085, 0.9739, 0.9584, 0.9527, 0.9519],
       "o-", label="无相位因子（03_sanity_flat）")
a.plot([0, 500, 1000, 1500], [1.0038, 0.2004, 0.2085, 0.2111],
       "s-", label="相位包络（04_pinn_envelope --flat）")
a.set_xlabel("Adam 步数"); a.set_ylabel("relL2 vs 解析解")
a.set_title("平板等深解析解 sanity check"); a.legend(fontsize=8); a.grid(alpha=.3)

# ---- (6) 去掉 WKB 相位后模态 1 系数 ----
a = ax[1, 2]
n2, om, dz = d["n2"], float(d["om"]), float(d["dz"])
import importlib.util
spec = importlib.util.spec_from_file_location("env", os.path.join(HERE, "04_pinn_envelope.py"))
env = importlib.util.module_from_spec(spec); spec.loader.exec_module(env)
B = env.build_data(False)
th = B["th"]
amp, ph = [], []
for i in range(NX):
    kb = int(d["kbot"][i]); col = d["psi"][i, :kb + 1] * np.exp(-1j * th[i])
    c = (n2[:kb + 1] / om ** 2 - 1.0)
    D2 = (np.diag(-2 * np.ones(kb + 1)) + np.diag(np.ones(kb), 1) + np.diag(np.ones(kb), -1)) / dz ** 2
    lam, phi = eigh(D2, np.diag(c))
    z = (phi * np.sqrt(c)[:, None]).T @ (np.sqrt(c) * col)
    amp.append(abs(z[-1])); ph.append(np.angle(z[-1]))
amp = np.array(amp); ph = np.unwrap(np.array(ph))
a.plot(xc / 1e3, amp / amp.mean(), "k-", label="|a1(x)| / mean")
a.set_xlabel("x (km)"); a.set_ylabel("归一化幅度")
a2 = a.twinx(); a2.plot(xc / 1e3, ph, "b--", label="arg a1(x) (rad)")
a2.set_ylabel("相位 (rad)")
a.set_title("去掉 exp(i*theta) 后模态 1 系数：幅度缓变、相位近平")
a.grid(alpha=.3)
h1, l1 = a.get_legend_handles_labels(); h2, l2 = a2.get_legend_handles_labels()
a.legend(h1 + h2, l1 + l2, fontsize=8, loc="best")

plt.tight_layout()
out = os.path.join(DOC, "fig_routeA_pilot.png")
plt.savefig(out, dpi=130)
print("saved", out)