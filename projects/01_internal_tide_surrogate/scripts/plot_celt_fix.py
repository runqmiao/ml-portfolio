import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
fm.fontManager.addfont('/System/Library/Fonts/Supplemental/Arial.ttf')
plt.rcParams['font.family'] = 'Arial'

old = np.load("../data/celt_py_r09.npz")
new = np.load("../data/celt_py_r09_v3.npz")
x = old["x_out"] / 1e3; z = old["z_out"]

fig, ax = plt.subplots(2, 2, figsize=(13, 8.5), constrained_layout=True,
                       gridspec_kw={"height_ratios": [1.4, 1]})

for a, d, t in [(ax[0, 0], old, "before fix: Re(u)"),
                (ax[0, 1], new, "after fix: Re(u)")]:
    fld = d["u"].real
    vmax = np.abs(fld).max()
    pc = a.pcolormesh(x, z, fld.T, shading="auto", cmap="RdBu_r",
                      vmin=-vmax, vmax=vmax)
    a.invert_yaxis(); a.set_xlabel("x [km]"); a.set_ylabel("depth [m]")
    a.set_title(t); fig.colorbar(pc, ax=a)

a = ax[1, 0]
for xq, col in [(20, "C0"), (80, "C1"), (140, "C2")]:
    ix = int(np.argmin(abs(x - xq)))
    a.plot(old["u"][ix, :].real, z, col, ls="--", lw=1, label="before x=%.0f" % xq)
    a.plot(new["u"][ix, :].real, z, col, lw=1.6, label="after x=%.0f" % xq)
a.invert_yaxis(); a.set_xlabel("Re(u) [m/s]"); a.set_ylabel("depth [m]")
a.set_title("vertical profiles, dashed=before, solid=after"); a.legend(fontsize=6, ncol=2)

a = ax[1, 1]
a.plot(x, np.abs(old["u"]).max(axis=1), label="before: max|u| over depth")
a.plot(x, np.abs(new["u"]).std(axis=1) * 3, label="after: 3 x std over depth")
a.set_xlabel("x [km]"); a.set_ylabel("m/s"); a.legend(fontsize=7)
a.set_title("vertical variability along the section")

fig.suptitle("CELT r09 u: depth-uniform before (std=1e-16) vs structured after (std=0.09)", fontsize=11)
fig.savefig("celt_u_fix_compare.png", dpi=150)
print("saved")
