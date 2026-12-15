"""Whole-domain inference and seabed mask restoration."""
from __future__ import annotations

from typing import Dict

import numpy as np
import torch
from torch import nn

from ..data.dataset import ResidualPointDataset


@torch.no_grad()
def predict_full_grid(
    model: nn.Module,
    dataset: ResidualPointDataset,
    device: torch.device,
) -> Dict[str, np.ndarray]:
    """
    Predict the residual over every water point and reconstruct the field.

    The model emits a standardised residual; it is converted back to physical
    units with the dataset's training statistics before adding the linear base.

    Returns (nx, nz) arrays (NaN on the seabed):
        ``u_res_pred``, ``u_pred`` (= u_lin + u_res_pred), ``u_lin``.
    """
    model.eval()
    feats = dataset.full_grid_features().to(device)
    xi, zi = dataset.grid_indices()

    res_norm = model(feats).detach().cpu().numpy().squeeze(axis=1)
    # Back to physical units.
    res_phys = res_norm * dataset.res_std + dataset.res_mean

    nx, nz = dataset.water_mask.shape
    u_res_pred = np.full((nx, nz), np.nan, dtype=float)
    u_res_pred[xi, zi] = res_phys

    u_lin = np.array(dataset.u_lin_grid, dtype=float)
    u_pred = u_lin + u_res_pred

    seabed = ~dataset.water_mask
    u_res_pred[seabed] = np.nan
    u_pred[seabed] = np.nan

    return {
        "u_res_pred": u_res_pred,
        "u_pred": u_pred,
        "u_lin": u_lin,
    }
