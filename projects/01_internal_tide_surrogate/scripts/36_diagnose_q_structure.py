"""Diagnose the vertical structure of the Q-forced TJ-A1 run.

Question: is the bottom-heavy profile (surface/near-bottom = 1/4.8) physical
high-mode content, or an aliasing artifact of the 1024-step staircase?

Test: smooth the bathymetry (Gaussian, sigma = 2/5/10 steps = 0.5/1.25/2.5 km)
while keeping the same grid, N2 and Q.  If nb@TJ and the modal distribution
converge as the steps are smoothed, the raw staircase is aliasing; if they
barely move, the high modes are real topographic scattering.
"""
from __future__ import annotations
import json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
from celtpy import celt                                  # noqa: E402

NPZ = ("/Users/miaorunqiao/mrq/mrqq/haixing/Linear_Internal_Wave_model/new/"
       "验证/section_start116_20p5_pass_TJA1_250km_1024pts_results.npz")
OUT = os.path.join(HERE, "synthetic", "physics", "q_structure_diag.json")
OMEGA = 2 * np.pi / (12.4 * 3600)
NM = 10
Q = 19.5
TJ_KM = 151.8


def gauss(y, sigma):
    if sigma <= 0:
        return y.copy()
    n = int(4 * sigma) + 1
    k = np.exp(-0.5 * (np.arange(-n, n + 1) / sigma) ** 2)
    k /= k.sum()
    pad = np.pad(y, n, mode="edge")
    return np.convolve(pad, k, mode="same")[n:-n]


def profile_metrics(sol, i, h):
    u = np.abs(sol["u"][i])
    top = float(np.interp(0.02 * h, sol["z_out"], u))
    bot = float(np.interp(0.98 * h, sol["z_out"], u))
    A = np.abs(sol["A"][1:, i])
    w = A ** 2
    return dict(nb=bot, surface=top, ratio_top_over_bot=top / bot if bot else np.nan,
                mode1_share=float(w[0] / w.sum()),
                mode_peak=int(np.argmax(A) + 1),
                A=np.round(A, 4).tolist())


def main():
    d = np.load(NPZ)
    H0 = np.asarray(d["H_profile"], float).ravel()
    N2 = np.asarray(d["N2_interpolated_values"], float)
    x = np.asarray(d["x_out"], float).ravel()
    z = np.asarray(d["z_out"], float).ravel()
    X = np.asarray(d["X_km"], float).ravel()[:-1] * 1e3
    A0 = np.zeros(NM, complex)
    B0 = np.zeros(NM, complex)
    i_tj = int(np.argmin(np.abs(x - TJ_KM * 1e3)))

    # raw step statistics: how much of the section is "sawtooth"
    dH = np.diff(H0)
    rep = {"raw_steps": dict(n=len(dH), median_abs=float(np.median(np.abs(dH))),
                             p90_abs=float(np.percentile(np.abs(dH), 90)),
                             zero_frac=float((np.abs(dH) < 0.5).mean() * 100)),
           "dx_km": float(np.mean(np.diff(X)) / 1e3), "runs": {}}

    for tag, sig in (("raw", 0), ("sigma2_0.5km", 2), ("sigma5_1.2km", 5),
                     ("sigma10_2.5km", 10)):
        H = gauss(H0, sig)
        # keep the section monotone-ish: smoothing must not create new noise
        sol = celt(H, X, A0, B0, N2.T, OMEGA, 0.0, 1e-2, x, z,
                   nmodes=NM, Q=Q, verbose=False)
        sol["z_out"] = z
        m = profile_metrics(sol, i_tj, H[i_tj])
        rep["runs"][tag] = m
        print(f"{tag:14s} nb@TJ={m['nb']:.4f}  surface={m['surface']:.4f}  "
              f"top/bot={m['ratio_top_over_bot']:.2f}  mode1_share={m['mode1_share']*100:.1f}%  "
              f"peak_mode={m['mode_peak']}")

    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(rep, f, ensure_ascii=False, indent=2)
    print("->", OUT)


if __name__ == "__main__":
    main()
