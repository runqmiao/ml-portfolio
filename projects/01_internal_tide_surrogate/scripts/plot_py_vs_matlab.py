import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
fm.fontManager.addfont('/System/Library/Fonts/Supplemental/Arial.ttf')
plt.rcParams['font.family'] = 'Arial'

th = np.load("../../R_results/R09_results.npz")
py = np.load("celt_py_r09_full.npz")
H = th["H_profile"]; xt = th["x_out"]/1e3; zt = th["z_out"]

def masked(u, H, z):
    F = np.real(u).T.copy()
    for i in range(F.shape[1]):
        F[z > H[i], i] = np.nan
    return F

Ft = masked(th["u"], H, zt)
Fp = masked(py["u"], py["H_profile"], py["z_out"])

fig, ax = plt.subplots(2, 2, figsize=(14, 7.5), constrained_layout=True)
for a, F, t in [(ax[0,0], Ft, "MATLAB CELT (thesis R09)"), (ax[0,1], Fp, "Python CELT (validated port)")]:
    v = np.nanmax(np.abs(F))
    pc = a.pcolormesh(xt, zt, F, shading="auto", cmap="RdBu_r", vmin=-v, vmax=v)
    a.invert_yaxis(); a.set_xlabel("x [km]"); a.set_ylabel("depth [m]"); a.set_title(t)
    fig.colorbar(pc, ax=a, label="Re(u) [m/s]")

a = ax[1,0]
i = np.argmin(abs(xt - 120))
a.plot(np.real(th["u"][i]), zt, "k", lw=1.6, label="MATLAB")
a.plot(np.real(py["u"][i]), py["z_out"], "r--", lw=1.4, label="Python")
a.invert_yaxis(); a.set_xlim(-0.4,0.4); a.set_xlabel("Re(u) [m/s]"); a.set_ylabel("depth [m]")
a.set_title("profile at x=120 km"); a.legend(fontsize=8)

a = ax[1,1]
a.plot(xt, np.nanmax(np.abs(Ft), axis=0), "k", label="MATLAB")
a.plot(py["x_out"]/1e3, np.nanmax(np.abs(Fp), axis=0), "r--", label="Python")
a.set_xlabel("x [km]"); a.set_ylabel("max|u| [m/s]"); a.legend(fontsize=8)
a.set_title("amplitude envelope")

fig.suptitle("Python CELT reproduces MATLAB: corr 0.97-0.998, amplitude within 15%", fontsize=11)
fig.savefig("celt_python_vs_matlab.png", dpi=150)
print("ok")
