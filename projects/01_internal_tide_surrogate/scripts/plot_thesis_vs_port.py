import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
fm.fontManager.addfont('/System/Library/Fonts/Supplemental/Arial.ttf')
plt.rcParams['font.family'] = 'Arial'

th = np.load("../../R_results/R09_results.npz")
po = np.load("../data/celt_py_r09.npz")

zt = th["z_out"]; xt = th["x_out"]/1e3; Ht = th["H_profile"]
ut = np.real(th["u"]).T.copy()
for i in range(ut.shape[1]):
    ut[zt > Ht[i], i] = np.nan

zp = po["z_out"]; xp = po["x_out"]/1e3
up = np.real(po["u"]).T

fig, ax = plt.subplots(1, 2, figsize=(14, 4.6), constrained_layout=True)
for a, X, Z, F, t in [(ax[0], xt, zt, ut, "thesis R09_results.npz (MATLAB CELT)"),
                      (ax[1], xp, zp, up, "celt_py_r09.npz (Python port, used for MITgcm)")]:
    v = np.nanmax(np.abs(F))
    pc = a.pcolormesh(X, Z, F, shading="auto", cmap="RdBu_r", vmin=-v, vmax=v)
    a.invert_yaxis(); a.set_xlabel("x [km]"); a.set_ylabel("depth [m]"); a.set_title(t)
    fig.colorbar(pc, ax=a, label="Re(u) [m/s]")
fig.suptitle("same section r09: thesis data has vertical structure; the port output is depth-uniform", fontsize=11)
fig.savefig("celt_thesis_vs_port.png", dpi=150)
print("ok")
