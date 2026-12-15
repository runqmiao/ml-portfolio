"""Visualisation helpers (labels kept in English for GitHub portability)."""
from __future__ import annotations

from typing import Dict, Optional, Sequence

import numpy as np
import matplotlib

matplotlib.use("Agg")  # headless backend
import matplotlib.pyplot as plt


def _shade_seabed(ax, x: np.ndarray, h: np.ndarray, zmax: float) -> None:
    ax.fill_between(x, h, zmax, color="0.25", zorder=3)
    ax.set_ylim(zmax, 0)  # depth increases downward


def _field(ax, x, z, field, title, vmax, cmap="RdBu_r",
           z_label="depth z [m]") -> None:
    pcm = ax.pcolormesh(
        x, z, np.ma.masked_invalid(field).T,
        cmap=cmap, vmin=-vmax, vmax=vmax, shading="auto", zorder=1,
    )
    ax.set_title(title, fontsize=11)
    ax.set_xlabel("x [m]")
    ax.set_ylabel(z_label)
    return pcm


def plot_field_panel(
    x: np.ndarray,
    z: np.ndarray,
    h: np.ndarray,
    u_lin: np.ndarray,
    u_true: np.ndarray,
    u_pred: np.ndarray,
    u_res_true: np.ndarray,
    u_res_pred: np.ndarray,
    path: str,
) -> None:
    """Five-panel comparison: linear, truth, corrected, and residuals."""
    # A normalised vertical coordinate (all values <= 1) signals the sigma grid.
    is_sigma = float(z.max()) <= 1.0
    z_label = r"sigma coord $\zeta=z/h$" if is_sigma else "depth z [m]"

    def _seabed(ax) -> None:
        if not is_sigma:
            _shade_seabed(ax, x, h, z.max())

    vmax = np.nanmax(np.abs(u_true))
    rmax = np.nanmax(np.abs(u_res_true))
    fig, axes = plt.subplots(3, 2, figsize=(14, 12))

    pcm = _field(axes[0, 0], x, z, u_lin, "CELT linear: $u_{lin}$", vmax,
                 z_label=z_label)
    _seabed(axes[0, 0])
    fig.colorbar(pcm, ax=axes[0, 0], shrink=0.85, label="[m/s]")

    pcm = _field(axes[0, 1], x, z, u_true, "Nonlinear truth: $u_{true}$", vmax,
                 z_label=z_label)
    _seabed(axes[0, 1])
    fig.colorbar(pcm, ax=axes[0, 1], shrink=0.85, label="[m/s]")

    pcm = _field(axes[1, 0], x, z, u_pred, "Corrected: $u_{pred}=u_{lin}+u_{res}$",
                 vmax, z_label=z_label)
    _seabed(axes[1, 0])
    fig.colorbar(pcm, ax=axes[1, 0], shrink=0.85, label="[m/s]")

    pcm = _field(axes[1, 1], x, z, u_res_pred, "Predicted residual", rmax,
                 cmap="viridis", z_label=z_label)
    _seabed(axes[1, 1])
    fig.colorbar(pcm, ax=axes[1, 1], shrink=0.85, label="[m/s]")

    pcm = _field(axes[2, 0], x, z, u_res_true, "True residual", rmax,
                 cmap="viridis", z_label=z_label)
    _seabed(axes[2, 0])
    fig.colorbar(pcm, ax=axes[2, 0], shrink=0.85, label="[m/s]")

    # Bottom-right: error between corrected and truth.
    err = u_pred - u_true
    emax = np.nanmax(np.abs(err)) if np.isfinite(err).any() else 1.0
    pcm = _field(axes[2, 1], x, z, err, "Correction error: $u_{pred}-u_{true}$",
                 emax, z_label=z_label)
    _seabed(axes[2, 1])
    fig.colorbar(pcm, ax=axes[2, 1], shrink=0.85, label="[m/s]")

    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_loss(history, path: str) -> None:
    """Training (and test) MSE curves on a log scale."""
    fig, ax = plt.subplots(figsize=(8, 5))
    epochs = np.arange(1, len(history.train_loss) + 1)
    ax.semilogy(epochs, history.train_loss, label="train MSE")
    if history.test_loss and np.isfinite(history.test_loss).any():
        ax.semilogy(epochs, history.test_loss, label="test MSE", linestyle="--")
    ax.axvline(history.best_epoch, color="gray", linestyle=":",
               label=f"best epoch {history.best_epoch}")
    ax.set_xlabel("epoch")
    ax.set_ylabel("MSE of residual $[(m/s)^2]$")
    ax.set_title("Training convergence")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_vertical_profiles(
    x: np.ndarray,
    z: np.ndarray,
    h: np.ndarray,
    u_lin: np.ndarray,
    u_true: np.ndarray,
    u_pred: np.ndarray,
    x_fractions: Sequence[float],
    path: str,
) -> None:
    """Vertical velocity profiles at selected horizontal locations."""
    is_sigma = float(z.max()) <= 1.0
    y_label = r"sigma coord $\zeta=z/h$" if is_sigma else "depth z [m]"
    n = len(x_fractions)
    fig, axes = plt.subplots(1, n, figsize=(4.5 * n, 5), sharey=True)
    if n == 1:
        axes = [axes]
    for ax, frac in zip(axes, x_fractions):
        col = int(np.clip(frac * (len(x) - 1), 0, len(x) - 1))
        # On the sigma grid every point is water; on the physical grid this
        # restricts the profile to the column's water column.
        water = z < h[col] if not is_sigma else np.ones_like(z, dtype=bool)
        zw = z[water]
        ax.plot(u_lin[col, water], zw, label="$u_{lin}$", color="tab:blue")
        ax.plot(u_true[col, water], zw, label="$u_{true}$", color="black", marker=".", ms=3)
        ax.plot(u_pred[col, water], zw, label="$u_{pred}$", color="tab:red", linestyle="--")
        ax.invert_yaxis()
        ax.set_title(f"x = {x[col]/1000:.1f} km")
        ax.set_xlabel("u [m/s]")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel(y_label)
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_metric_bars(
    metrics_lin: Dict[str, float],
    metrics_pred: Dict[str, float],
    path: str,
) -> None:
    """Side-by-side RMSE and R^2 for linear vs corrected predictions."""
    labels = ["RMSE [m/s]", "$R^2$"]
    lin_vals = [metrics_lin["rmse"], metrics_lin["r2"]]
    pred_vals = [metrics_pred["rmse"], metrics_pred["r2"]]
    xpos = np.arange(2)
    width = 0.35
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    for ax, i in zip(axes, range(2)):
        ax.bar(xpos, [lin_vals[i], pred_vals[i]],
               color=["tab:blue", "tab:red"], width=0.55)
        ax.set_xticks(xpos)
        ax.set_xticklabels(["linear", "corrected"])
        ax.set_title(labels[i])
        for j, v in enumerate([lin_vals[i], pred_vals[i]]):
            ax.text(j, v, f"{v:.3g}", ha="center", va="bottom")
        ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
