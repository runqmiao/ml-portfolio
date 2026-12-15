"""
The baseline the residual network must beat: horizontal interpolation.

Why this baseline and not a polynomial
--------------------------------------
The scarce data in this project is *horizontal coverage*: a few sections are
observed, everything in between is not. The physically meaningful question is
therefore: "does the network reconstruct the unobserved transects better than
simply interpolating between the neighbouring observed ones?"

That is the spatial analogue of LOCF in time-series imputation, and it is the
baseline a reviewer will reach for first. A global polynomial is the wrong
comparison (the residual oscillates in x with the internal-tide wavelength,
so a low-order global fit cannot represent it at all -- see
``07_residual_complexity.py``).

Method
------
For every held-out column ``j``, take the nearest observed columns ``jL < j < jR``
on either side and linearly interpolate the residual along x at each vertical
level:

    u_res(j, zeta) = (1 - w) u_res(jL, zeta) + w u_res(jR, zeta),
    w = (j - jL) / (jR - jL)

Then ``u_pred = u_lin + u_res_interp``, exactly as the network does. Training
columns are used as the "observed" set; held-out columns are never touched.

Reported per gap width
----------------------
    linear        : the uncorrected CELT linear field
    interp        : residual interpolation baseline (this script)
    network       : best trained residual network at that width (from the
                    stress-test CSV, if available)

Usage
-----
    python scripts/08_interp_baseline.py
    python scripts/08_interp_baseline.py --npz data/ideal/stress/ideal_w21_e08.npz
    python scripts/08_interp_baseline.py --sweep        # all cached widths
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    finite = np.isfinite(y_true) & np.isfinite(y_pred)
    yt, yp = y_true[finite], y_pred[finite]
    err = yp - yt
    return {
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "r2": float(1.0 - np.sum(err ** 2) / np.sum((yt - yt.mean()) ** 2)),
        "max_abs_error": float(np.max(np.abs(err))),
        "n_points": int(yt.size),
    }


def residual_interp(u_res: np.ndarray, train_cols: np.ndarray,
                    test_cols: np.ndarray) -> np.ndarray:
    """
    Linear interpolation of the residual along x onto the held-out columns.

    Nearest observed column on each side; if a test column sits outside the
    observed range, fall back to the nearest observed column (constant
    extrapolation) -- flagged by the caller if that ever happens.
    """
    out = np.full((len(test_cols), u_res.shape[1]), np.nan)
    obs = np.asarray(sorted(train_cols))
    for k, j in enumerate(test_cols):
        left = obs[obs < j]
        right = obs[obs > j]
        if left.size and right.size:
            jl, jr = left[-1], right[0]
            w = (j - jl) / (jr - jl)
            out[k] = (1.0 - w) * u_res[jl] + w * u_res[jr]
        elif left.size:
            out[k] = u_res[left[-1]]
        elif right.size:
            out[k] = u_res[right[0]]
    return out


def gap_width(test_cols: np.ndarray, train_cols: np.ndarray) -> int:
    """Largest consecutive run of held-out columns (the real data-free gap)."""
    best = run = 0
    prev = None
    for j in sorted(test_cols):
        if prev is not None and j == prev + 1:
            run += 1
        else:
            run = 1
        best = max(best, run)
        prev = j
    return best


def analyse(path: str) -> dict:
    data = np.load(path, allow_pickle=True)
    u_lin, u_true, u_res = data["u_lin"], data["u_true"], data["u_res"]
    train_cols = np.asarray(data["train_cols"])
    test_cols = np.asarray(data["test_cols"])

    interp = residual_interp(u_res, train_cols, test_cols)
    u_pred_i = u_lin[test_cols] + interp

    m_lin = metrics(u_lin[test_cols], u_true[test_cols])
    m_int = metrics(u_pred_i, u_true[test_cols])

    return {
        "npz": os.path.relpath(path, ROOT),
        "n_held_cols": int(len(test_cols)),
        "gap_width": gap_width(test_cols, train_cols),
        "linear": m_lin,
        "interp": m_int,
    }


def network_reference(width: int) -> dict | None:
    """
    Seed-averaged held-out RMSE at this gap width.

    Deliberately NOT the best seed: picking the best of several runs and
    comparing it against a deterministic baseline is the very selection bias
    the stress test exists to expose.
    """
    files = glob.glob(os.path.join(ROOT, "outputs", "stress_test", "stress_results_*.csv"))
    rows = []
    for f in files:
        with open(f, encoding="utf-8") as fh:
            header = fh.readline().strip().split(",")
            idx = {k: i for i, k in enumerate(header)}
            for line in fh:
                row = line.strip().split(",")
                if not row or len(row) < len(header):
                    continue
                if row[idx["axis"]] != "width":
                    continue
                if int(float(row[idx["section_width"]])) != width:
                    continue
                rows.append({"rmse": float(row[idx["rmse_pred_held"]]),
                             "model": row[idx["model"]]})
    if not rows:
        return None
    vals = np.array([r["rmse"] for r in rows])
    by_model = {m: float(np.mean([r["rmse"] for r in rows if r["model"] == m]))
                for m in sorted({r["model"] for r in rows})}
    return {"rmse": float(vals.mean()),
            "std": float(vals.std(ddof=1)) if vals.size > 1 else 0.0,
            "n_runs": int(vals.size), "by_model": by_model}


def main() -> None:
    ap = argparse.ArgumentParser(description="Residual interpolation baseline.")
    ap.add_argument("--npz", default=os.path.join(ROOT, "data", "ideal", "ideal_paired.npz"))
    ap.add_argument("--sweep", action="store_true",
                    help="analyse every cached stress-test dataset")
    ap.add_argument("--outdir", default=os.path.join(ROOT, "outputs", "stress_test"))
    args = ap.parse_args()

    paths = ([args.npz] if not args.sweep
             else sorted(glob.glob(os.path.join(ROOT, "data", "ideal", "stress", "*.npz"))))

    rows = []
    print("=" * 92)
    print("残差横向插值基线 vs 神经网路（留出断面）")
    print("=" * 92)
    print(f"{'间隙宽':>5}{'线性':>9}{'插值':>9}{'MLP均值':>10}"
          f"{'SIREN均值':>11}{'插值/MLP':>10}{'插值/SIREN':>11}")
    print("-" * 92)

    for p in paths:
        if not os.path.isabs(p):
            p = os.path.join(ROOT, p)
        r = analyse(p)
        w = r["gap_width"]
        net = network_reference(w)
        ratio = (r["interp"]["rmse"] / net["rmse"]) if net else float("nan")
        rows.append({**r, "network": net, "interp_over_network": ratio})
        bm = net["by_model"] if net else {}
        r_mlp = (r["interp"]["rmse"] / bm["mlp"]) if "mlp" in bm else float("nan")
        r_sir = (r["interp"]["rmse"] / bm["siren"]) if "siren" in bm else float("nan")
        print(f"{w:>5}{r['linear']['rmse']:>9.5f}{r['interp']['rmse']:>9.5f}"
              f"{bm.get('mlp', float('nan')):>10.5f}{bm.get('siren', float('nan')):>11.5f}"
              f"{r_mlp:>10.2f}{r_sir:>11.2f}")

    print("-" * 92)
    print("比值 > 1 表示神经网络更好；< 1 表示『直接插值』更好。")

    os.makedirs(args.outdir, exist_ok=True)
    out = os.path.join(args.outdir, "interp_baseline" + ("_sweep" if args.sweep else "") + ".json")
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(rows, fh, indent=2, ensure_ascii=False)
    print(f"\n已保存 {os.path.relpath(out, ROOT)}")


if __name__ == "__main__":
    main()
