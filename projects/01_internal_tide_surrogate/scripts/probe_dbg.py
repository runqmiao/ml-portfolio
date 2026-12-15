import sys, os
import numpy as np
sys.path.insert(0, "scripts")
import celt_py_dbg as cp

orig_modes = cp.modes
cnt = {"n": 0}

def wrapped(dz, N2, omega):
    ph, c = orig_modes(dz, N2, omega)
    if cnt["n"] < 6:
        print("modes nz=%d ph%s std_col0=%.3f std_col1=%.3f C0=%.2f C1=%.2f" %
              (len(N2), ph.shape, np.std(ph[:, 0]), np.std(ph[:, 1]), c[0], c[1]))
    cnt["n"] += 1
    return ph, c

cp.modes = wrapped

# replicate 142 inputs
from scipy.interpolate import interp1d
H, x_km = None, None
L = open(os.path.join("schism_2dv_r09", "hgrid.gr3")).read().split("\n")
ne, nn = (int(v) for v in L[1].split())
nx = nn // 2
H = np.array([float(L[2 + i].split()[3]) for i in range(nx)])
lon = np.array([float(L[2 + i].split()[1]) for i in range(nx)])
lat = np.array([float(L[2 + i].split()[2]) for i in range(nx)])
dl = np.diff(lon) * np.pi / 180 * np.cos(np.radians(0.5 * (lat[1:] + lat[:-1]))) * 6371.0
dt = np.diff(lat) * np.pi / 180 * 6371.0
x_km = np.concatenate([[0], np.cumsum(np.hypot(dl, dt))])

d = np.load(os.path.join("..", "R_results", "R09_results.npz"))
N2_raw = d["N2_interpolated_values"]
z_raw = d["z_out"]
f_prof = interp1d(np.linspace(0, 1, N2_raw.shape[1]), N2_raw, axis=1,
                  bounds_error=False, fill_value="extrapolate")
N2_at_s = f_prof(np.linspace(0, 1, len(H)))
z_desc = np.linspace(z_raw.max(), z_raw.min(), 400)
N2 = np.zeros((len(H), 400))
for i in range(len(H)):
    N2[i] = np.interp(z_desc, z_raw, N2_at_s[:, i])
N2 = np.clip(N2, 1e-8, None)

A0 = np.zeros(2, complex); B0 = np.zeros(2, complex); B0[1] = 0.05
x = x_km * 1000.0
z = z_desc
X = 0.5 * (x[:-1] + x[1:])
u, p, h, A, B, c, k, uA, uB, pA, pB = cp.celt(H[::-1], X, A0, B0, N2[::-1],
                                               2 * np.pi / (12.4 * 3600), 0.0, 0.01, x, z)
print("u std max", np.abs(np.std(u, axis=1)).max(), "|u|max", np.abs(u).max())
