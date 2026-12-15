"""Tests for model forward passes and the model factory."""
import torch

from celt_resnn.config import TrainConfig
from celt_resnn.models import build_model
from celt_resnn.models.mlp import MLPResidual
from celt_resnn.models.siren import SirenResidual


def test_mlp_forward():
    m = MLPResidual(input_dim=3, hidden_layers=4, hidden_features=32)
    x = torch.randn(16, 3)
    y = m(x)
    assert y.shape == (16, 1)
    assert torch.isfinite(y).all()


def test_siren_forward():
    m = SirenResidual(input_dim=3, hidden_layers=4, hidden_features=32)
    x = torch.rand(16, 3)
    y = m(x)
    assert y.shape == (16, 1)
    assert torch.isfinite(y).all()


def test_factory():
    for kind in ("mlp", "siren"):
        cfg = TrainConfig(model_type=kind, hidden_layers=3, hidden_features=32)
        m = build_model(cfg, input_dim=2)
        assert isinstance(m, MLPResidual if kind == "mlp" else SirenResidual)
        assert m(torch.rand(8, 2)).shape == (8, 1)
