"""Run the Python CELT on the TJ-A1 section with different damping closures.

Scenarios
---------
S0  nu = 1e-2 (the MATLAB default), calibrated incidence B0 = 0.045
S1  nu = 0    (lossless; shows how far the un-damped resonance goes)
S2  alpha(x) from the observed along-slope decay, L = 381 km
    (HRET14 amplitude fit):  alpha_1 = 1/L [1/m], distributed over modes as
    alpha_n = alpha_1 (c_1 / c_n)^2, the same mode dependence as the viscous
    term in CELT (alpha ~ (N^2 - w^2)/c^2).
S3  same as S2 with 2x the rate, S4 with 0.5x (sensitivity)

Outputs
-------
synthetic/physics/pycelt_alpha_TJA1.npz   profiles and diagnostics
synthetic/physics/pycelt_alpha_TJA1.json  numbers

Usage
-----
    python 32_pycelt_alpha.py
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)

from celtpy import celt, precompute_modes          # noqa: E402

NPZ_IN = ("/Users/miaorunqiao/mrq/mrqq/haixing/Linear_Internal_Wave_model/"
          "new/验证/section_start116_20p5_pass_TJA1_250km_1024pts_results.npz")
OUT_NPZ = os.path.join(HERE, "synthetic", "physics", "pycelt_alpha_TJA1.npz")
OUT_JSON = os.path.join(HERE, "synthetic", "physics", "pycelt_alpha_TJA1.json")

OMEGA = 2 * np.pi / (12.4 * 3600)
NM = 10
B0_CAL = 0.045          # calibrated incidence (0.10 * 0.45)
L_DECAY_KM = 381.0      # HRET14 amplitude e-folding scale
TJ_X_KM = 151.8


def _smooth(y, win=9):
    """Running mean, edges handled by shrinking the window."""
    y = np.asarray(y, float)
    half = win // 2
    out = np.empty_like(y)
    for j in range(y.size):
        lo, hi = max(0, j - half), min(y.size, j + half + 1)
        out[j] = y[lo:hi].mean()
    return out


def near_bottom(u, x, z, hloc, frac=0.98):
    """|u| at `frac` of the *local* depth, for every x column.

    `hloc` is the local water depth at each x (the solver returns it as ``h``).
    """
    out = np.full(x.size, np.nan)
    for j in range(x.size):
        col = np.abs(u[j])
        if not np.any(np.isfinite(col)):
            continue
        target = frac * hloc[j]
        out[j] = np.interp(target, z, col)
    return out


def main():
    d = np.load(NPZ_IN)
    H = np.asarray(d["H_profile"], float).ravel()
    N2 = np.asarray(d["N2_interpolated_values"], float)
    x = np.asarray(d["x_out"], float).ravel()
    z = np.asarray(d["z_out"], float).ravel()
    X = np.asarray(d["X_km"], float).ravel()[:-1] * 1e3
    nsec = H.size

    A0 = np.zeros(NM, dtype=complex)
    B0 = np.zeros(NM, dtype=complex)
    B0[1] = B0_CAL

    # modes first: the alpha profile needs c(x)
    Nz = z.size
    Z = np.linspace(-np.nanmax(H), 0.0, Nz + 1)
    Z = 0.5 * (Z[1:] + Z[:-1])
    dz = float(np.nanmean(np.diff(Z)))
    _, c_ref, _ = precompute_modes(H, np.flipud(N2), Z, dz, OMEGA, 0.0,
                                   NM, verbose=False)

    # light smoothing of c(x) before building alpha: the staircase geometry
    # makes c(x) jump by up to a cell size from section to section, which is
    # discretisation noise, not physics.
    c_s = c_ref.copy()
    for n in range(NM):
        c_s[n] = _smooth(c_s[n], 9)

    alpha1 = np.full(nsec, 1.0 / (L_DECAY_KM * 1e3))          # [1/m]
    alpha_modes = alpha1[None, :] * (c_s[1, :][None, :] / c_s) ** 2

    scenarios = {
        "S0_nu1e-2": dict(nu=1e-2, alpha=None),
        "S1_lossless": dict(nu=0.0, alpha=None),
        "S2_alpha_L381": dict(nu=0.0, alpha=alpha_modes),
        "S3_alpha_L381_x2": dict(nu=0.0, alpha=2.0 * alpha_modes),
        "S4_alpha_L381_x0.5": dict(nu=0.0, alpha=0.5 * alpha_modes),
    }

    store, report = {}, {}
    for name, kw in scenarios.items():
        print(f"--- {name}")
        sol = celt(H, X, A0, B0, N2.T, OMEGA, 0.0, kw["nu"], x, z,
                   nmodes=NM, alpha_extra=kw["alpha"], verbose=False)
        nb = near_bottom(sol["u"], x, z, sol["h"])
        net = sol["flux_net"].sum(0)
        i_tj = int(np.argmin(np.abs(x - TJ_X_KM * 1e3)))

        # vertical profile at TJ-A1 relative to the local depth
        hloc = H[i_tj]
        prof = np.abs(sol["u"][i_tj])
        prof = np.where(z <= hloc, prof, np.nan)

        store[name] = dict(nb=nb, net=net, prof=prof, A=sol["A"], B=sol["B"])
        report[name] = dict(
            nb_max=float(np.nanmax(nb)),
            nb_at_TJ=float(nb[i_tj]),
            nb_at_TJ_sigma90=float(np.nanmax(prof[z <= 0.90 * hloc])),
            net_drift_pct=float(net[-1] / net[0] - 1) * 100,
            peak_x_km=float(x[np.nanargmax(nb)] / 1e3),
            flux_surviving_pct=float(net[i_tj] / net[-1] * 100),
        )
        print("   nb@TJ=%.4f m/s  drift=%.2f%%" %
              (nb[i_tj], report[name]["net_drift_pct"]))

    np.savez_compressed(OUT_NPZ, x=x, z=z, H=H, c=c_ref,
                        **{f"{k}_{m}": v[m] for k, v in store.items()
                           for m in ("nb", "net", "prof")})
    with open(OUT_JSON, "w") as fh:
        json.dump(report, fh, indent=2, ensure_ascii=False)

    print("\n=== TJ-A1 近底 (σ≈0.98) M2 振幅对比 ===")
    print("  观测 ADCP(去正压)      0.0122 - 0.0163 m/s")
    print("  SCHISM 2DV            0.0219 m/s")
    for k, v in report.items():
        print(f"  {k:22s}{v['nb_at_TJ']:.4f} m/s   (峰值 {v['nb_max']:.4f}"
              f" @ {v['peak_x_km']:.0f} km)")
    print(f"\nwrote {OUT_NPZ}\nwrote {OUT_JSON}")


if __name__ == "__main__":
    main()
