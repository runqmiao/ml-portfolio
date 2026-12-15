"""
End-to-end experiment pipeline shared by the MLP and SIREN entry points.

The pipeline generates (or reuses) the idealised dataset, trains the residual
network, reconstructs the whole-domain corrected field, evaluates against the
held-out transect, and writes checkpoints, metrics, and figures.
"""
from __future__ import annotations

import json
import os
from typing import Dict, Optional

import numpy as np
import torch

from .config import ExperimentConfig, IdealDataConfig, TrainConfig
from .data.ideal import generate_fields, save_dataset
from .data.dataset import ResidualPointDataset
from .models import build_model, resolve_device
from .train import Trainer
from .eval import predict_full_grid, evaluate
from .viz import (
    plot_field_panel,
    plot_loss,
    plot_vertical_profiles,
    plot_metric_bars,
)


def _ensure_data(data_cfg: IdealDataConfig, data_dir: str) -> str:
    """Generate the paired dataset if needed and return the npz path."""
    npz_path = os.path.join(data_dir, "ideal_paired.npz")
    if not os.path.exists(npz_path):
        fields = generate_fields(data_cfg)
        save_dataset(fields, data_cfg, data_dir)
    return npz_path


def _metrics_on_columns(
    columns: np.ndarray,
    u_true: np.ndarray,
    u_lin: np.ndarray,
    u_pred: np.ndarray,
) -> Dict[str, Dict[str, float]]:
    cols = np.asarray(columns)
    return {
        "linear": evaluate(u_true[cols], u_lin[cols]),
        "corrected": evaluate(u_true[cols], u_pred[cols]),
    }


def run_pipeline(
    exp_cfg: ExperimentConfig,
    project_root: str,
    data_dir: Optional[str] = None,
    npz_path: Optional[str] = None,
) -> Dict:
    """
    Execute the full experiment and return a summary dictionary.

    Parameters
    ----------
    npz_path:
        Optional explicit path to an already-built paired ``.npz`` (used for
        the real-topography dataset). When supplied, the idealised
        generate-if-missing step is skipped.
    """
    data_cfg = exp_cfg.data
    train_cfg = exp_cfg.train
    run_name = exp_cfg.run_name

    data_dir = data_dir or os.path.join(project_root, "data", "ideal")
    ckpt_dir = os.path.join(project_root, "outputs", "checkpoints")
    fig_dir = os.path.join(project_root, "outputs", "figures")
    met_dir = os.path.join(project_root, "outputs", "metrics")
    for d in (data_dir, ckpt_dir, fig_dir, met_dir):
        os.makedirs(d, exist_ok=True)

    if npz_path is not None:
        npz_path = npz_path
    else:
        npz_path = _ensure_data(data_cfg, data_dir)

    device = resolve_device(train_cfg.device)
    print(f"[{run_name}] device: {device}")

    train_ds = ResidualPointDataset(
        npz_path, split="train",
        use_topography=train_cfg.use_topography_feature,
    )
    # The held-out set reuses the training residual statistics so that no
    # test-distribution information leaks into the standardisation.
    test_ds = ResidualPointDataset(
        npz_path, split="test",
        use_topography=train_cfg.use_topography_feature,
        res_stats=train_ds.res_stats,
    )
    print(f"[{run_name}] train points: {len(train_ds)} | test points: {len(test_ds)}")

    model = build_model(train_cfg, input_dim=train_ds.input_dim)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[{run_name}] model: {train_cfg.model_type} | parameters: {n_params}")

    trainer = Trainer(train_cfg, model, train_ds, test_ds, device=device)
    history = trainer.train(verbose_every=max(1, train_cfg.epochs // 10))

    ckpt_path = os.path.join(ckpt_dir, f"{run_name}.pt")
    trainer.save_checkpoint(ckpt_path)

    # Whole-domain prediction (dataset carries the full grid + mask).
    pred = predict_full_grid(model, train_ds, device)
    u_pred = pred["u_pred"]
    u_lin = pred["u_lin"]
    u_res_pred = pred["u_res_pred"]

    stored = np.load(npz_path, allow_pickle=True)
    u_true = stored["u_true"]
    x, z, h = stored["x"], stored["z"], stored["h"]
    test_cols = stored["test_cols"]
    train_cols = stored["train_cols"]

    # Metrics on the held-out transect and over the whole water column.
    test_metrics = _metrics_on_columns(test_cols, u_true, u_lin, u_pred)
    all_metrics = {
        "linear": evaluate(u_true, u_lin),
        "corrected": evaluate(u_pred, u_true),
    }
    metrics = {
        "run_name": run_name,
        "model_type": train_cfg.model_type,
        "n_parameters": n_params,
        "held_out_section": test_metrics,
        "all_water": all_metrics,
    }
    met_path = os.path.join(met_dir, f"{run_name}_metrics.json")
    with open(met_path, "w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=2)

    # ---- Figures ----
    plot_field_panel(
        x, z, h, u_lin, u_true, u_pred,
        stored["u_res"], u_res_pred,
        os.path.join(fig_dir, f"{run_name}_field_panel.png"),
    )
    plot_loss(history, os.path.join(fig_dir, f"{run_name}_loss.png"))
    plot_vertical_profiles(
        x, z, h, u_lin, u_true, u_pred,
        x_fractions=[0.25, 0.5, 0.75],
        path=os.path.join(fig_dir, f"{run_name}_vertical_profiles.png"),
    )
    plot_metric_bars(
        test_metrics["linear"], test_metrics["corrected"],
        os.path.join(fig_dir, f"{run_name}_metric_bars.png"),
    )

    print(f"[{run_name}] held-out RMSE  linear={test_metrics['linear']['rmse']:.4f} "
          f"corrected={test_metrics['corrected']['rmse']:.4f}")
    print(f"[{run_name}] held-out R2    linear={test_metrics['linear']['r2']:.4f} "
          f"corrected={test_metrics['corrected']['r2']:.4f}")
    return {"metrics": metrics, "checkpoint": ckpt_path, "metrics_path": met_path}
