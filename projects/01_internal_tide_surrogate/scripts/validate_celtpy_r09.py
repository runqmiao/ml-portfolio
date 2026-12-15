import numpy as np, time, sys
sys.path.insert(0, "..")
from celtpy.solver import celt

d = np.load("../../R_results/R09_results.npz")
H = d["H_profile"]; Xs = d["x_out"]; z = d["z_out"]
N2 = np.clip(d["N2_interpolated_values"].T, 3e-8, None)     # (sections, levels), surface first
Nm = 10
A0 = np.zeros(Nm, complex)
B0 = np.zeros(Nm, complex); B0[1] = 0.05
X = 0.5 * (Xs[:-1] + Xs[1:])
print("H", H.shape, H[0], H[-1], "N2", N2.shape, "Nz", len(z))

t0 = time.time()
sol = celt(
    H, X, A0, B0, N2, 2 * np.pi / (12.4 * 3600), 0.0, 0.01, Xs, z,
    nmodes=Nm, verbose=False, method="global")
u, p, h, A, B, c, k, uA, uB, pA, pB = (sol.u, sol.p, sol.h, sol.A, sol.B, sol.c, sol.k, sol.uA, sol.uB, sol.pA, sol.pB)
print("done in %.1f s  |u|max %.4f" % (time.time() - t0, np.abs(u).max()))
np.savez("celt_py_r09_full.npz", u=u, p=p, h=h, A=A, B=B, c=c, k=k,
         uA=uA, uB=uB, pA=pA, pB=pB, H_profile=H, x_out=Xs, z_out=z,
         N2_interpolated_values=d["N2_interpolated_values"])

ut = d["u"]; print("thesis |u|max", np.abs(ut).max())
for xq in [20, 50, 80, 120, 160]:
    i = np.argmin(abs(Xs - xq * 1e3))
    a = np.real(ut[i]); b = np.real(u[i])
    m = np.isfinite(a) & (z <= H[i])
    if m.sum() > 20:
        cc = np.corrcoef(a[m], b[m])[0, 1]
        print("x=%d km corr=%.3f  |u|th=%.3f |u|py=%.3f" % (xq, cc, np.abs(a[m]).max(), np.abs(b[m]).max()))
