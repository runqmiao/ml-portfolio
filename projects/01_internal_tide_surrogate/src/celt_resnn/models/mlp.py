"""Baseline multi-layer perceptron that maps coordinates to the residual."""
from __future__ import annotations

import torch
from torch import nn


class MLPResidual(nn.Module):
    """
    Standard fully-connected network.

    Input  : normalised coordinates (x, z) [, local depth h]  -> dim 2 or 3
    Output : predicted velocity residual ``u_res``            -> dim 1

    The corrected field is recovered outside the model as
    ``u_pred = u_lin + u_res``.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_layers: int = 5,
        hidden_features: int = 128,
    ) -> None:
        super().__init__()
        if hidden_layers < 1:
            raise ValueError("hidden_layers must be >= 1")

        layers: list[nn.Module] = [
            nn.Linear(input_dim, hidden_features),
            nn.GELU(),
        ]
        for _ in range(hidden_layers - 1):
            layers.append(nn.Linear(hidden_features, hidden_features))
            layers.append(nn.GELU())
        layers.append(nn.Linear(hidden_features, 1))
        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)
