import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
fm.fontManager.addfont('/System/Library/Fonts/Supplemental/Arial.ttf')
plt.rcParams['font.family'] = 'Arial'

d = np.load("../data/celt_py_r09.npz")
u = d["u"]; p = d["p"]; x = d["x_out"] / 1e3; z = d["z_out"]
c = d["c"]; A = d["A"]; B = d["B"]

fig, ax = plt.subplots(2, 2, figsize=(13, 8.5), constrained_layout=True)

for a, fld, title in [(ax[0, 0], u.real, "Re(u)  [m/s]"),
                      (ax[0, 1], p.real, "Re(p) [m/s2]")]:
    vmax = np.abs(fld).max()
    pc = a.pcolormesh(x, z, fld.T, shading="auto", cmap="RdBu_r",
                      vmin=-vmax, vmax=vmax)
    a.invert_yaxis()
    a.set_xlabel("x [km]"); a.set_ylabel("depth [m]")
    a.set_title(title)
    fig.colorbar(pc, ax=a)

for a, xq, col in [(ax[1, 0], 20, "C0"), (ax[1, 0], 80, "C1"), (ax[1, 0], 140, "C2")]:
    ix = int(np.argmin(abs(x - xq)))
    a.plot(u[ix, :].real, z, col, label="x=%.0f km" % xq)
a = ax[1, 0]
a.invert_yaxis(); a.set_xlabel("Re(u) [m/s]"); a.set_ylabel("depth [m]")
a.set_title("vertical profiles of Re(u)")
a.legend(fontsize=8)

ax[1, 1].plot(x, c[:, 0], label="c[:,0]  (0.2-2.9 m/s)")
ax[1, 1].plot(x, c[:, 1], label="c[:,1]  (28-180 m/s)")
ax[1, 1].set_xlabel("x [km]"); ax[1, 1].set_ylabel("mode speed [m/s]")
ax[1, 1].set_title("mode speeds: one column is barotropic")
ax[1, 1].legend(fontsize=8)

fig.suptitle("CELT r09: u and p are vertically uniform (std/|max| = %.1e)"
             % (np.std(np.abs(u[50, :])) / np.abs(u).max()), fontsize=11)
fig.savefig("celt_u_p_check.png", dpi=150)
print("saved")
