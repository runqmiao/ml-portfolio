"""
How hard is the residual, really? A polynomial ceiling diagnostic.

Motivation
----------
The README reports R^2 ~ 0.999 for the residual network. A reviewer will ask
the obvious follow-up: *is that evidence that the network learned the
nonlinear physics, or is the target simply an easy smooth function?*

This script answers it without training anything. The residual in this project
is constructed analytically from the linear field:

    u_res(x, z) = f(x, z/h, h)

i.e. a smooth, deterministic function of three normalised coordinates. If a
low-order polynomial in those same three coordinates already reaches the
network's error level, then the network's score measures *function
approximation*, not physics learning. That is neither a bug nor a failure --
it is the honest interpretation, and it tells us exactly what must change
(real nonlinear truth) before the score means more.

Two variants are fitted:

    full   : (x, z/h, h)            -- the same inputs the network receives
    no_h   : (x, z/h)               -- drops the local-depth feature

The gap between them is the value of the topography input, measured directly.

Everything is fitted on the training columns only and evaluated on the
held-out columns, so the comparison with the network is apples-to-apples.

Usage
-----
    python scripts/07_residual_complexity.py
    python scripts/07_residual_complexity.py --npz data/ideal/stress/ideal_w21_e08.npz
"""
from __future__ import annotations

import argparse
import itertools
import json
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# ---------------------------------------------------------------------------
# Feature construction
# ---------------------------------------------------------------------------
def polynomial_design(feats: np.ndarray, degree: int) -> np.ndarray:
    """All monomials of the given features up to ``degree`` (no intercept only)."""
    n_vars = feats.shape[1]
    cols = [np.ones(len(feats))]
    for d in range(1, degree + 1):
        for idx in itertools.combinations_with_replacement(range(n_vars), d):
            term = np.ones(len(feats))
            for j in idx:
                term = term * feats[:, j]
            cols.append(term)
    return np.column_stack(cols)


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


def main() -> None:
    ap = argparse.ArgumentParser(description="Polynomial ceiling for the residual.")
    ap.add_argument("--npz", default=os.path.join(ROOT, "data", "ideal", "ideal_paired.npz"))
    ap.add_argument("--degrees", default="1,2,3,4,5,6,7")
    ap.add_argument("--outdir", default=os.path.join(ROOT, "outputs", "stress_test"))
    args = ap.parse_args()

    path = args.npz if os.path.isabs(args.npz) else os.path.join(ROOT, args.npz)
    data = np.load(path, allow_pickle=True)
    x = data["x"]; z = data["z"]; h = data["h"]
    water = data["water_mask"]
    u_lin = data["u_lin"]; u_true = data["u_true"]; u_res = data["u_res"]
    train_cols = np.asarray(data["train_cols"]); test_cols = np.asarray(data["test_cols"])

    x_scale = float(data["x_scale"]) if "x_scale" in data.files else float(x.max())
    z_scale = float(data["z_scale"]) if "z_scale" in data.files else float(z.max())
    h_scale = float(data["h_scale"]) if "h_scale" in data.files else float(h.max())

    xi, zi = np.where(water)
    X = np.stack([x[xi] / x_scale, z[zi] / z_scale, h[xi] / h_scale], axis=1)

    is_train = np.isin(xi, train_cols)
    is_test = np.isin(xi, test_cols)

    print(f"数据：{os.path.relpath(path, ROOT)}")
    print(f"水体点 {len(xi)}（训练列 {is_train.sum()} / 留出列 {is_test.sum()}）")
    print(f"残差能量 RMS {np.sqrt(np.nanmean(u_res ** 2)):.5f} m/s，"
          f"线性场 RMS {np.sqrt(np.nanmean(u_lin ** 2)):.5f} m/s → "
          f"残差占线性 {np.sqrt(np.nanmean(u_res ** 2)) / np.sqrt(np.nanmean(u_lin ** 2)) * 100:.1f}%")

    degrees = [int(d) for d in args.degrees.split(",") if d.strip()]
    results = {"npz": os.path.relpath(path, ROOT), "degrees": {}}

    print("\n" + "=" * 88)
    print("多项式回归天花板（只用训练列拟合，在留出列评估）")
    print("=" * 88)
    print(f"{'阶数':>4} {'特征':<6} {'项数':>6} {'残差 RMSE':>12} {'残差 R²':>10} "
          f"{'校正后 RMSE':>13} {'校正后 R²':>11}")
    print("-" * 88)

    for variant, keep in (("full", [0, 1, 2]), ("no_h", [0, 1])):
        for d in degrees:
            F = X[:, keep]
            A = polynomial_design(F, d)
            A_tr, y_tr = A[is_train], u_res[xi[is_train], zi[is_train]]
            ok = np.isfinite(y_tr)
            coef, *_ = np.linalg.lstsq(A_tr[ok], y_tr[ok], rcond=None)
            pred_res = A @ coef

            m_res = metrics(u_res[xi[is_test], zi[is_test]], pred_res[is_test])
            u_pred_test = u_lin[xi[is_test], zi[is_test]] + pred_res[is_test]
            m_field = metrics(u_true[xi[is_test], zi[is_test]], u_pred_test)

            results["degrees"].setdefault(variant, {})[str(d)] = {
                "n_terms": int(A.shape[1]),
                "residual": m_res,
                "corrected_field": m_field,
            }
            print(f"{d:>4} {variant:<6} {A.shape[1]:>6} {m_res['rmse']:>12.5f} "
                  f"{m_res['r2']:>10.4f} {m_field['rmse']:>13.5f} {m_field['r2']:>11.4f}")
        print("-" * 88)

    # Reference points taken from the existing network runs (README 5.3).
    print("\n参考（README 5.3，留出断面 1434 点）：")
    print("  MLP   校正后 RMSE 0.00112 / R² 0.9996")
    print("  SIREN 校正后 RMSE 0.00145 / R² 0.9993")
    print("  线性  校正前 RMSE 0.00605 / R² 0.9875")

    os.makedirs(args.outdir, exist_ok=True)
    out = os.path.join(args.outdir, "polynomial_ceiling.json")
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2, ensure_ascii=False)
    print(f"\n已保存 {os.path.relpath(out, ROOT)}")


if __name__ == "__main__":
    main()
