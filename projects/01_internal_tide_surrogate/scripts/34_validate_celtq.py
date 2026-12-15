"""Validate the CELT_Q (barotropic-flux) formulation added to celtpy.

Checks, in order of strength:
  1. linearity in Q
  2. up/down symmetry: flipping the topography must give the same
     conversion (up to the direction the energy leaves)
  3. weak-step limit: for a small step the flux-forced solution must agree
     with the original CELT driven by an incident *barotropic wave*, since
     barotropic reflection (the thing CELT_Q removes) is O(dH/H)
  4. monotonicity of the cumulative conversion along a monotone slope

Run:  ~/anaconda3/envs/ML/bin/python scripts/34_validate_celtq.py
"""
import sys
import numpy as np

sys.path.insert(0, ".")
from celtpy import celt                                      # noqa: E402

RHO0 = 1025.0
OMEGA = 2 * np.pi / (12.4 * 3600)
F0 = 0.0
NM = 6


def column(nsec, N2val=1.0e-4, Nz=400):
    return np.full((nsec, Nz), N2val)


def conversion(sol, nm_from=0):
    """Total baroclinic energy flux leaving the domain, W/m per unit width."""
    A, B, c, H = sol["A"], sol["B"], sol["c"], sol["H"]
    # energy leaving the domain: B at the left end, A at the right end
    left = np.sum(0.5 * RHO0 * c[nm_from:, 0] * H[0]
                  * np.abs(B[nm_from:, 0]) ** 2)
    right = np.sum(0.5 * RHO0 * c[nm_from:, -1] * H[-1]
                   * np.abs(A[nm_from:, -1]) ** 2)
    return float(left + right), float(left), float(right)


def run_q(H, X, N2, Q, z, x, method="march"):
    A0 = np.zeros(NM)
    B0 = np.zeros(NM)
    return celt(H, X, A0, B0, N2, OMEGA, F0, 0.0, x, z, nmodes=NM,
                method=method, verbose=False, Q=Q)


def run_wave(H, X, N2, u_bt, z, x):
    """Original CELT, incident barotropic wave of velocity amplitude u_bt."""
    A0 = np.zeros(NM + 1)
    A0[0] = u_bt
    B0 = np.zeros(NM + 1)
    return celt(H, X, A0, B0, N2, OMEGA, F0, 0.0, x, z, nmodes=NM + 1,
                method="march", verbose=False)


def slope(hmax=3000.0, hmin=600.0, nstep=12):
    H = np.linspace(hmax, hmin, nstep + 1)
    X = np.linspace(0, 200e3, nstep + 1)[:-1]
    return H, X


def main():
    z = np.arange(5, 3000, 5.0)
    H, X = slope()
    N2 = column(len(H))
    x = np.linspace(-100e3, 300e3, 200)

    print("=" * 60)
    print("1) linearity in Q")
    for Q in (50.0, 100.0, 200.0):
        s = run_q(H, X, N2, Q, z, x)
        tot, _, _ = conversion(s)
        print(f"   Q={Q:6.0f} m2/s -> conversion {tot/1e3:8.3f} kW/m "
              f"(per unit width)   peak |u|={np.abs(s['u']).max():.4f} m/s")

    print("=" * 60)
    print("2) up/down symmetry (deep->shallow vs shallow->deep)")
    s1 = run_q(H, X, N2, 100.0, z, x)
    H2, X2 = H[::-1], X.copy()
    s2 = run_q(H2, X2, column(len(H2)), 100.0, z, x)
    t1, l1, r1 = conversion(s1)
    t2, l2, r2 = conversion(s2)
    print(f"   deep->shallow  total {t1/1e3:8.3f} kW/m  (left {l1/1e3:.3f}"
          f", right {r1/1e3:.3f})")
    print(f"   shallow->deep  total {t2/1e3:8.3f} kW/m  (left {l2/1e3:.3f}"
          f", right {r2/1e3:.3f})")
    print(f"   relative difference: {abs(t1-t2)/max(t1,t2)*100:.2f} %")

    print("=" * 60)
    print("3) weak-step limit vs original CELT barotropic-wave forcing")
    print(f"   {'dH/H':>8} {'Q-CELT kW/m':>14} {'wave-CELT kW/m':>16}"
          f" {'ratio':>8}")
    for dH in (0.02, 0.05, 0.1, 0.2):
        Hw = np.array([3000.0, 3000.0 * (1 - dH)])
        Xw = np.array([0.0])
        Nw = column(2)
        Q = 100.0
        ub = Q / Hw[0]
        sq = run_q(Hw, Xw, Nw, Q, z, x)
        sw = run_wave(Hw, Xw, Nw, ub, z, x)
        tq, _, _ = conversion(sq)
        tw, _, _ = conversion(sw, nm_from=1)   # skip barotropic row
        print(f"   {dH:8.2f} {tq/1e3:14.3f} {tw/1e3:16.3f} {tw/tq:8.3f}")

    print("=" * 60)
    print("4) cumulative conversion along the slope (must be monotone)")
    s = run_q(H, X, N2, 100.0, z, x)
    A, c, Hb = s["A"], s["c"], s["H"]
    # net rightward baroclinic flux on each flat
    net = s["flux_net"].sum(axis=0) * RHO0
    print("   section  H[m]    net rightward flux [kW/m]")
    for i in range(len(Hb)):
        print(f"   {i:7d} {Hb[i]:6.0f} {net[i]/1e3:14.3f}")
    print(f"   monotone increasing: {bool(np.all(np.diff(net) >= -1e-6))}")

    print("=" * 60)
    print("5) march vs global on the same Q problem")
    for m in ("march", "global"):
        s = run_q(H, X, N2, 100.0, z, x, method=m)
        tot, _, _ = conversion(s)
        print(f"   {m:6s} conversion {tot/1e3:8.3f} kW/m")


if __name__ == "__main__":
    main()
