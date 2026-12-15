# -*- coding: utf-8 -*-
"""真实断面（R06 CELT）与 2DV 脊算例的临界坡度参数 γ(x) 诊断。"""
import os, json
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["PingFang HK", "Heiti TC", "Songti SC", "Arial Unicode MS", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(PROJ, "results")
OM_M2 = 1.405189028e-4
OM_K1 = 7.2921e-5
F = 5.11e-5

# ---------- 真实断面 ----------
d = np.load(os.path.join(PROJ, "data", "real", "R06_results.npz"), allow_pickle=True)
X = d["X_km"]                      # km
H = d["H_profile"]
N2 = d["N2_interpolated_values"]   # (1800, 1025)，z 由 new_depth 给出
ZD = d["new_depth"]

# 底边界上的 N²（取最靠近海底的那个格点）
Nb = np.array([np.interp(H[i], ZD, N2[:, i]) for i in range(X.size)])
Nb = np.maximum(Nb, 2 * OM_M2 ** 2)

dH = np.gradient(H, X * 1000.0)     # m/m
def smooth(v, w=21):
    k = np.ones(w) / w
    pad = w // 2
    return np.convolve(np.pad(v, pad, mode="edge"), k, mode="valid")[:v.size]
slope = np.abs(smooth(dH))           # 5 km 滑窗，压掉地形小尺度毛刺


def gamma(om, nb, sl):
    s = np.sqrt(np.maximum(om ** 2 - F ** 2, 1e-12) / np.maximum(nb - om ** 2, 1e-12))
    return sl / s


Nb = smooth(Nb, 11)
g2 = gamma(OM_M2, Nb, slope)
g1 = gamma(OM_K1, Nb, slope)

def stats(g, name, x):
    near = np.mean((g > 0.8) & (g < 1.2))
    sup = np.mean(g >= 1.2)
    return dict(name=name, gmax=float(np.nanmax(g)), gmed=float(np.nanmedian(g)),
                near_crit_frac=float(near), supercrit_frac=float(sup),
                x_near_crit_km=[float(v) for v in x[(g > 0.8) & (g < 1.2)][::max(1, int(near*x.size)//6)]])

out = {"section": "R06 real (Li & Xie-like)", "L_km": float(X[-1]),
       "M2": stats(g2, "M2", X), "K1": stats(g1, "K1", X)}

# ---------- 2DV 脊算例 ----------
case = os.path.join(PROJ, "schism_2dv_ridge")
lines = open(os.path.join(case, "hgrid.gr3")).read().splitlines()
n = int(lines[1].split()[1])
h2 = np.array([-float(l.split()[3]) for l in lines[2:2 + n]])
x2 = np.arange(n) * 1.0

# 读 ts.ic 的每节点剖面取底层 N²
tl = open(os.path.join(case, "ts.ic")).read().splitlines()
nv = int(tl[0].split()[0])
prof = np.zeros((n, nv, 2))
idx = 1
for i in range(n):
    for j in range(nv):
        p = tl[idx].split(); idx += 1
        prof[i, j] = [float(p[2]), float(p[3])]   # z, T
# 用 T 近似密度（淡水温标即可，只求 N² 量级）
rho = 1027.0 - 0.2 * (prof[:, :, 1] - 4.0)
z = prof[:, :, 0]
N2b = np.zeros(n)
for i in range(n):
    zi = z[i]; ri = rho[i]
    dz = np.diff(zi)
    nn = -9.81 / 1027.0 * np.gradient(ri, zi)
    nn = np.maximum(nn, 1e-9)
    N2b[i] = nn[0]           # 底层
N2b = np.maximum(N2b, 2 * OM_M2 ** 2)
sl2 = np.abs(smooth(np.gradient(h2, 1000.0), 21))
g2b = gamma(OM_M2, N2b, sl2)
g1b = gamma(OM_K1, N2b, sl2)
out["ridge_2dv"] = {"M2": stats(g2b, "M2", x2), "K1": stats(g1b, "K1", x2),
                    "H_shallow": float(h2[0]), "H_deep": float(h2[-1])}

json.dump(out, open(os.path.join(RES, "criticality.json"), "w"), ensure_ascii=False, indent=1)

fig, ax = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
ax[0].fill_between(X, 0, H, color="0.85", lw=0)
ax[0].plot(X, H, "k-", lw=1)
ax[0].invert_yaxis(); ax[0].set_ylabel("水深 (m)")
ax[0].set_title("真实断面地形与临界坡度参数（M2）")
ax2 = ax[0].twinx()
ax2.plot(X, g2, "C3-", lw=1.2, label="γ (M2)")
ax2.axhline(1.0, color="C3", ls="--", lw=0.8)
ax2.set_ylabel("γ = 坡度 / 特征线斜率（M2）", color="C3")
ax2.set_ylim(0, 2.2); ax2.axhspan(0.8, 1.2, color="C3", alpha=0.12, lw=0)
ax2.legend(loc="upper right")

ax[1].fill_between(X, 0, H, color="0.85", lw=0)
ax[1].plot(X, H, "k-", lw=1); ax[1].invert_yaxis()
ax[1].set_ylabel("水深 (m)"); ax[1].set_xlabel("断面距离 (km)")
ax[1].set_title("临界坡度参数（K1）")
ax3 = ax[1].twinx()
ax3.plot(X, g1, "C0-", lw=1.2, label="γ (K1)")
ax3.axhline(1.0, color="C0", ls="--", lw=0.8)
ax3.set_ylabel("γ = 坡度 / 特征线斜率（K1）", color="C0")
ax3.set_ylim(0, 3.2); ax3.axhspan(0.8, 1.2, color="C0", alpha=0.12, lw=0); ax3.legend(loc="upper right")

plt.tight_layout()
for ext in ("png", "pdf"):
    plt.savefig(os.path.join(RES, "criticality_real_section." + ext), dpi=160, bbox_inches="tight")
print("M2: γmax %.2f 近临界段占比 %.1f%%  超临界占比 %.1f%%" % (out["M2"]["gmax"], 100*out["M2"]["near_crit_frac"], 100*out["M2"]["supercrit_frac"]))
print("K1: γmax %.2f 近临界段占比 %.1f%%  超临界占比 %.1f%%" % (out["K1"]["gmax"], 100*out["K1"]["near_crit_frac"], 100*out["K1"]["supercrit_frac"]))
print("ridge 2DV M2: γmax %.2f 近临界 %.1f%%" % (out["ridge_2dv"]["M2"]["gmax"], 100*out["ridge_2dv"]["M2"]["near_crit_frac"]))
print("saved results/criticality_real_section.png")
