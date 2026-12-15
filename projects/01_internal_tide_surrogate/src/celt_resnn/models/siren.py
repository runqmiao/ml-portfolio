"""
SIREN network (Sitzmann et al., NeurIPS 2020).

Sinusoidal activations are well suited to the oscillatory nature of internal
tides and yield high-fidelity representation of smooth fields and steep wave
fronts. The special weight initialisation keeps the sine layers within a
well-conditioned regime throughout the network.
"""
from __future__ import annotations

import math

import torch
from torch import nn


class SineLayer(nn.Module):
    """A linear layer followed by a sine activation with frequency ``omega``."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        omega: float = 30.0,
        is_first: bool = False,
    ) -> None:
        super().__init__()
        self.omega = omega
        self.linear = nn.Linear(in_features, out_features)
        self._init_weights(in_features, is_first)

    def _init_weights(self, in_features: int, is_first: bool) -> None:
        with torch.no_grad():
            if is_first:
                bound = 1.0 / in_features
            else:
                bound = math.sqrt(6.0 / in_features) / self.omega
            self.linear.weight.uniform_(-bound, bound)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sin(self.omega * self.linear(x))


class SirenResidual(nn.Module):
    """
    Coordinate-to-residual SIREN.

    Input  : normalised coordinates (x, z) [, h] -> dim 2 or 3
    Output : velocity residual ``u_res``         -> dim 1
    """

    def __init__(
        self,
        input_dim: int,
        hidden_layers: int = 5,
        hidden_features: int = 128,
        first_omega: float = 30.0,
        hidden_omega: float = 30.0,
    ) -> None:
        super().__init__()
        if hidden_layers < 1:
            raise ValueError("hidden_layers must be >= 1")

        layers: list[nn.Module] = [
            SineLayer(input_dim, hidden_features, first_omega, is_first=True)
        ]
        for _ in range(hidden_layers - 1):
            layers.append(
                SineLayer(hidden_features, hidden_features, hidden_omega)
            )
        # Final linear layer with SIREN-scaled initialisation.
        final = nn.Linear(hidden_features, 1)
        with torch.no_grad():
            bound = math.sqrt(6.0 / hidden_features) / hidden_omega
            final.weight.uniform_(-bound, bound)
        layers.append(final)
        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)
