"""Q-forced baseline on the TJ-A1 section: barotropic flux in, baroclinic out.

Q comes from the SCHISM 2DV boundary budget (u_bt = 0.71 cm/s over H = 2750 m
-> Q ~ 19.5 m^2/s). No hand-set B0: the only input is the conserved transport.
"""
from __future__ import annotations
import json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
from celtpy import celt, precompute_modes                       # noqa: E402

NPZ_IN = ("/Users/miaorunqiao/mrq/mrqq/haixing/Linear_Internal_Wave_model/"
          "new/验证/section_start116_20p5_pass_TJA1_250km_1024pts_results.npz")
OUT = os.path.join(HERE, "synthetic", "physics", "q_forced_tja1.json")
OMEGA = 2 * np.pi / (12.4 * 3600)
NM = 10
Q_SCHISM = 19.5          # m^2/s, from SCHISM boundary (0.71 cm/s x 2750 m)
TJ_KM = 151.8


def near_bottom(u, x, z, hloc, frac=0.98):
    out = np.full(x.size, np.nan)
    for j in range(x.size):
        col = np.abs(u[j])
        if np.any(np.isfinite(col)):
            out[j] = np.interp(frac * hloc[j], z, col)
    return out


def main():
    d = np.load(NPZ_IN)
    H = np.asarray(d["H_profile"], float).ravel()
    N2 = np.asarray(d["N2_interpolated_values"], float)
    x = np.asarray(d["x_out"], float).ravel()
    z = np.asarray(d["z_out"], float).ravel()
    X = np.asarray(d["X_km"], float).ravel()[:-1] * 1e3
    A0 = np.zeros(NM, dtype=complex)
    B0 = np.zeros(NM, dtype=complex)      # Q forcing only, no wave incidence
    i_tj = int(np.argmin(np.abs(x - TJ_KM * 1e3)))

    rep = {"Q_ref": Q_SCHISM, "runs": {}}
    for tag, q, nu in (("nu1e-2", Q_SCHISM, 1e-2),
                       ("lossless", Q_SCHISM, 0.0),
                       ("q0.5", 0.5 * Q_SCHISM, 1e-2),
                       ("q1.5", 1.5 * Q_SCHISM, 1e-2),
                       ("q2.0", 2.0 * Q_SCHISM, 1e-2)):
        sol = celt(H, X, A0, B0, N2.T, OMEGA, 0.0, nu, x, z,
                   nmodes=NM, Q=q, verbose=False)
        nb = near_bottom(sol["u"], x, z, sol["h"])
        net = sol["flux_net"].sum(0)
        hloc = H[i_tj]
        prof = np.abs(sol["u"][i_tj])
        prof = np.where(z <= hloc, prof, np.nan)
        rep["runs"][tag] = dict(
            q=q, nu=nu,
            nb_at_TJ=float(nb[i_tj]),
            nb_max=float(np.nanmax(nb)),
            peak_x_km=float(x[np.nanargmax(nb)] / 1e3),
            surface_peak_at_TJ=float(np.nanmax(prof[z <= 0.05 * hloc])),
            net_first=float(net[0]), net_last=float(net[-1]),
            net_drift_pct=float(net[-1] / net[0] - 1) * 100 if net[0] else np.nan,
            u_bt_implied_at_TJ=float(q / hloc),
        )
        print(f"{tag:9s} Q={q:5.1f}  nb@TJ={nb[i_tj]:.4f} m/s  "
              f"peak={np.nanmax(nb):.4f}@{x[np.nanargmax(nb)]/1e3:.0f}km  "
              f"drift={rep['runs'][tag]['net_drift_pct']:+.1f}%")

    rep["reference"] = dict(obs=[0.0122, 0.0163], schism=0.0219,
                            celt_B0_045=0.0891)
    q1 = rep["runs"]["nu1e-2"]["nb_at_TJ"]
    rep["verdict"] = dict(
        ratio_to_schism=float(q1 / 0.0219),
        ratio_to_obs_mid=float(q1 / 0.01425),
        b0_equivalent=float(q1 / 0.0891 * 0.045),
    )
    print(json.dumps(rep["verdict"], indent=2))
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(rep, f, ensure_ascii=False, indent=2)
    print("->", OUT)


if __name__ == "__main__":
    main()
