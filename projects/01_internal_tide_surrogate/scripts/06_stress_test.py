"""
Stress test for the CELT residual network: where does it actually break?

The default experiment reports one favourable operating point (3-column
held-out transects, weakly nonlinear residual epsilon=0.08) and one seed.
That leaves two questions unanswered, which a reviewer will ask:

    1. How wide can a data-free transect gap get before the correction stops
       working?  (``section_width`` sweep)
    2. How strong can the unresolved nonlinearity get before the network can
       no longer absorb it?  (``epsilon`` sweep)

Both are answerable *without* any new data, because the truth in this project
is a parametric synthetic field: we simply change its difficulty. The sweep
therefore maps the **validity envelope** of the method instead of advertising
one lucky number.

Methodology notes (each keeps a comparison honest):

    * The paired dataset is generated ONCE per (width, epsilon) cell with a
      fixed data seed, so all model seeds see byte-identical targets.
    * Only the training seed varies (model init + batch order). Every cell is
      repeated over several seeds and reported as mean +/- std; a difference
      smaller than one std is not a difference.
    * Standardisation statistics come from the training columns only
      (handled by ``ResidualPointDataset``); the held-out set reuses them.
    * Held-out metrics are reported on the untouched test columns, plus the
      train/test RMSE ratio as the "gap penalty".

Outputs
-------
    outputs/stress_test/stress_results.csv   one row per (cell, model, seed)
    outputs/stress_test/stress_summary.json  aggregated mean/std per cell
    outputs/stress_test/stress_curve.png     the two sweeps, plotted

Usage
-----
    python scripts/06_stress_test.py                  # full sweep (~30-60 min)
    python scripts/06_stress_test.py --quick          # smoke test, 30 epochs
    python scripts/06_stress_test.py --epochs 600 --seeds 42,43,44
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from celt_resnn.config import IdealDataConfig, TrainConfig          # noqa: E402
from celt_resnn.data.ideal import generate_fields, save_npz         # noqa: E402
from celt_resnn.data.dataset import ResidualPointDataset            # noqa: E402
from celt_resnn.models import build_model, resolve_device           # noqa: E402
from celt_resnn.train import Trainer, set_seed                      # noqa: E402
from celt_resnn.eval import predict_full_grid, evaluate             # noqa: E402

# ---------------------------------------------------------------------------
# Sweep definition
# ---------------------------------------------------------------------------
# Baseline cell (reproduces the README operating point).
BASE_WIDTH = 3
BASE_EPS = 0.08

# Axis 1: widen the held-out transect (same nonlinearity as the baseline).
WIDTH_SWEEP = [3, 7, 11, 15, 21]

# Axis 2: strengthen the unresolved nonlinearity (same width as the baseline).
EPS_SWEEP = [0.08, 0.16, 0.24, 0.32]

MODELS = ["mlp", "siren"]
DATA_SEED = 42          # fixed: identical targets across model seeds


# ---------------------------------------------------------------------------
# Data cache
# ---------------------------------------------------------------------------
def build_or_load(width: int, eps: float, cache_dir: str) -> tuple[str, int]:
    """Return (npz path, number of held-out columns) for one sweep cell."""
    tag = f"ideal_w{width:02d}_e{int(round(eps * 100)):02d}"
    path = os.path.join(cache_dir, tag + ".npz")
    cfg = IdealDataConfig(
        section_width=width,
        epsilon=eps,
        seed=DATA_SEED,
    )
    if not os.path.exists(path):
        fields = generate_fields(cfg)
        save_npz(fields, cfg, path)
    data = np.load(path, allow_pickle=True)
    return path, int(len(data["test_cols"]))


def column_metrics(npz_path: str, cols_key: str, u_pred: np.ndarray) -> dict:
    """Metrics restricted to a set of columns (train or held-out)."""
    data = np.load(npz_path, allow_pickle=True)
    cols = np.asarray(data[cols_key])
    return evaluate(data["u_true"][cols], u_pred[cols])


# ---------------------------------------------------------------------------
# One run
# ---------------------------------------------------------------------------
def run_one(npz_path: str, model_type: str, seed: int, epochs: int,
            device: torch.device) -> dict:
    """Train one residual network and evaluate it on the held-out transects."""
    train_ds = ResidualPointDataset(npz_path, split="train", use_topography=True)
    test_ds = ResidualPointDataset(
        npz_path, split="test", use_topography=True, res_stats=train_ds.res_stats
    )

    cfg = TrainConfig(model_type=model_type, seed=seed, epochs=epochs)
    set_seed(seed)
    model = build_model(cfg, input_dim=train_ds.input_dim)

    trainer = Trainer(cfg, model, train_ds, test_ds, device=device)
    t0 = time.time()
    trainer.train(verbose_every=0)          # silent: this script prints its own
    seconds = time.time() - t0

    pred = predict_full_grid(model, train_ds, device)
    u_pred = pred["u_pred"]

    data = np.load(npz_path, allow_pickle=True)
    held = column_metrics(npz_path, "test_cols", u_pred)
    seen = column_metrics(npz_path, "train_cols", u_pred)
    full = evaluate(data["u_true"], u_pred)

    return {
        "model": model_type,
        "seed": seed,
        "n_parameters": int(sum(p.numel() for p in model.parameters())),
        "train_seconds": round(seconds, 1),
        "rmse_lin_held": evaluate(data["u_true"][np.asarray(data["test_cols"])],
                                  data["u_lin"][np.asarray(data["test_cols"])])["rmse"],
        "rmse_pred_held": held["rmse"],
        "r2_pred_held": held["r2"],
        "maxerr_pred_held": held["max_abs_error"],
        "rmse_pred_train": seen["rmse"],
        "gap_penalty": held["rmse"] / seen["rmse"] if seen["rmse"] > 0 else np.nan,
        "rmse_pred_full": full["rmse"],
        "r2_pred_full": full["r2"],
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description="Stress test the residual network.")
    ap.add_argument("--epochs", type=int, default=600, help="epochs per run")
    ap.add_argument("--seeds", type=str, default="42,43,44", help="comma separated")
    ap.add_argument("--quick", action="store_true",
                    help="30 epochs, single seed, small sweep (smoke test)")
    ap.add_argument("--outdir", type=str, default=os.path.join(ROOT, "outputs", "stress_test"))
    ap.add_argument("--axis", choices=["width", "eps", "both"], default="both",
                    help="run only one sweep axis (keeps a long sweep in two batches)")
    args = ap.parse_args()

    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    if args.quick:
        args.epochs = 30
        seeds = [42]

    width_sweep, eps_sweep = WIDTH_SWEEP, EPS_SWEEP
    if args.quick:
        width_sweep, eps_sweep = [3, 11], [0.08]

    cache_dir = os.path.join(ROOT, "data", "ideal", "stress")
    os.makedirs(cache_dir, exist_ok=True)
    os.makedirs(args.outdir, exist_ok=True)

    device = resolve_device(None)
    print(f"device: {device} | epochs: {args.epochs} | seeds: {seeds}")

    # Cells: axis 1 (wider gap) + axis 2 (stronger nonlinearity), baseline once.
    cells: list[tuple[str, int, float]] = []
    if args.axis in ("width", "both"):
        for w in width_sweep:
            cells.append(("width", w, BASE_EPS))
    if args.axis in ("eps", "both"):
        for e in eps_sweep:
            if abs(e - BASE_EPS) > 1e-12:
                # param 记 epsilon（不是宽度），否则不同非线性强度会被聚成一组
                cells.append(("eps", e, e))

    tag = "both" if args.axis == "both" else args.axis
    csv_path = os.path.join(args.outdir, f"stress_results_{tag}.csv")
    fields = ["axis", "param", "section_width", "epsilon", "model", "seed",
              "n_parameters", "train_seconds", "n_held_cols",
              "rmse_lin_held", "rmse_pred_held", "r2_pred_held",
              "maxerr_pred_held", "rmse_pred_train", "gap_penalty",
              "rmse_pred_full", "r2_pred_full"]

    rows: list[dict] = []
    t_start = time.time()
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for axis, param, eps in cells:
            width = param if axis == "width" else BASE_WIDTH
            npz_path, n_held = build_or_load(width, eps, cache_dir)
            for model_type in MODELS:
                for seed in seeds:
                    row = run_one(npz_path, model_type, seed, args.epochs, device)
                    row.update({"axis": axis, "param": param, "section_width": width,
                                "epsilon": eps, "n_held_cols": n_held})
                    rows.append(row)
                    writer.writerow({k: row[k] for k in fields})
                    fh.flush()
                    print(f"  [{axis}={param:<5}] {model_type:<5} seed={seed} "
                          f"held RMSE {row['rmse_pred_held']:.5f} "
                          f"(linear {row['rmse_lin_held']:.5f})  "
                          f"R2 {row['r2_pred_held']:.4f}  "
                          f"gap x{row['gap_penalty']:.2f}  "
                          f"{row['train_seconds']}s")

    # ---- Aggregate (mean / std over seeds, per cell x model) ----
    agg: dict[str, dict] = {}
    for row in rows:
        key = f"{row['axis']}|{row['param']}|{row['epsilon']}|{row['model']}"
        agg.setdefault(key, {"axis": row["axis"], "param": row["param"],
                             "model": row["model"],
                             "section_width": row["section_width"],
                             "epsilon": row["epsilon"],
                             "rmse": [], "r2": [], "gap": [],
                             "rmse_lin": row["rmse_lin_held"]})
        agg[key]["rmse"].append(row["rmse_pred_held"])
        agg[key]["r2"].append(row["r2_pred_held"])
        agg[key]["gap"].append(row["gap_penalty"])

    summary = {}
    for key, v in agg.items():
        summary[key] = {
            "axis": v["axis"], "param": v["param"], "model": v["model"],
            "section_width": v["section_width"], "epsilon": v["epsilon"],
            "n_seeds": len(v["rmse"]),
            "rmse_mean": float(np.mean(v["rmse"])),
            "rmse_std": float(np.std(v["rmse"], ddof=1)) if len(v["rmse"]) > 1 else 0.0,
            "r2_mean": float(np.mean(v["r2"])),
            "r2_std": float(np.std(v["r2"], ddof=1)) if len(v["r2"]) > 1 else 0.0,
            "gap_mean": float(np.mean(v["gap"])) if np.all(np.isfinite(v["gap"])) else float("nan"),
            "rmse_lin": float(v["rmse_lin"]),
        }

    with open(os.path.join(args.outdir, f"stress_summary_{tag}.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, ensure_ascii=False)

    # ---- Print the two sweeps ----
    for axis, title in (("width", "A. 加宽无数据断面（epsilon 固定 0.08）"),
                        ("eps", "B. 加强未解析非线性（断面宽固定 3 列）")):
        print("\n" + "=" * 86)
        print(title)
        print("=" * 86)
        print(f"{'参数':>8} {'模型':<6} {'RMSE 线性':>11} {'RMSE 校正':>16} "
              f"{'R² 校正':>16} {'间隙惩罚':>9}")
        print("-" * 86)
        for key, v in sorted(summary.items(), key=lambda kv: (kv[1]["axis"] != axis,
                                                             kv[1]["param"], kv[1]["model"])):
            if v["axis"] != axis:
                continue
            pm = f"±{v['rmse_std']:.5f}" if v["n_seeds"] > 1 else ""
            r2m = f"±{v['r2_std']:.4f}" if v["n_seeds"] > 1 else ""
            print(f"{v['param']:>8} {v['model']:<6} {v['rmse_lin']:>11.5f} "
                  f"{v['rmse_mean']:>10.5f}{pm:>6} {v['r2_mean']:>10.4f}{r2m:>6} "
                  f"{v['gap_mean']:>8.2f}")
        print("-" * 86)

    print(f"\n总耗时 {(time.time() - t_start) / 60:.1f} min")
    print(f"结果：{csv_path}")
    print(f"汇总：{os.path.join(args.outdir, f'stress_summary_{tag}.json')}")


if __name__ == "__main__":
    main()
