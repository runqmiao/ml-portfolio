"""Model constructors and a model factory."""
from __future__ import annotations

import torch

from ..config import TrainConfig
from .mlp import MLPResidual
from .siren import SirenResidual

__all__ = ["MLPResidual", "SirenResidual", "build_model", "resolve_device"]


def resolve_device(requested: str | None = None) -> torch.device:
    """
    Pick the compute device. Apple-Silicon MPS is used when available,
    otherwise the run falls back to CPU.
    """
    if requested is not None:
        return torch.device(requested)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def build_model(cfg: TrainConfig, input_dim: int) -> torch.nn.Module:
    """Instantiate the configured residual network."""
    if cfg.model_type == "mlp":
        return MLPResidual(
            input_dim=input_dim,
            hidden_layers=cfg.hidden_layers,
            hidden_features=cfg.hidden_features,
        )
    if cfg.model_type == "siren":
        return SirenResidual(
            input_dim=input_dim,
            hidden_layers=cfg.hidden_layers,
            hidden_features=cfg.hidden_features,
            first_omega=cfg.siren_first_omega,
            hidden_omega=cfg.siren_hidden_omega,
        )
    raise ValueError(f"Unknown model_type: {cfg.model_type}")
