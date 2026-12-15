"""
Tests for the real-topography paired dataset.

The genuine CELT ``.npz`` is gitignored and absent in CI, so these tests build
a small synthetic CELT-style ``.npz`` (complex velocity amplitude, physical
depth grid, real depth profile) with the same field structure and exercise the
sigma-coordinate real generator against it.
"""
import os

import numpy as np

from celt_resnn.config import RealDataConfig
from celt_resnn.data.real_topography import generate_real_fields
from celt_resnn.data.dataset import ResidualPointDataset


def _make_synthetic_npz(tmp_path):
    """Create a minimal CELT-style npz with a complex velocity amplitude."""
    nx0, nz0 = 120, 200
    z = np.linspace(0.0, 3000.0, nz0)
    x = np.linspace(0.0, 300_000.0, nx0)
    h = np.linspace(800.0, 3000.0, nx0)

    u = np.full((nx0, nz0), np.nan + 1j * np.nan, dtype=complex)
    for j in range(nx0):
        water = z < h[j]
        zeta = z[water] / h[j]
        u[j, water] = (
            np.sin(np.pi * zeta) * np.exp(1j * 2 * np.pi * x[j] / 100_000.0)
        )

    path = os.path.join(tmp_path, "synth_results.npz")
    np.savez(path, u=u, x_out=x, new_depth=z, H_profile=h)
    return path


def _fields(tmp_path):
    npz = _make_synthetic_npz(tmp_path)
    cfg = RealDataConfig(
        npz_path=npz, nx=60, nz=40,
        n_test_sections=3, section_width=3,
    )
    return generate_real_fields(cfg, project_root=None)


def test_sigma_grid_all_water_and_finite(tmp_path):
    f = _fields(tmp_path)
    # Every sigma-grid point is a valid water point.
    assert f.water_mask.dtype == bool
    assert f.water_mask.all()
    for arr in (f.u_lin, f.u_true, f.u_res):
        assert np.isfinite(arr).all()


def test_residual_is_weak_and_additive(tmp_path):
    f = _fields(tmp_path)
    # u_true = u_lin + u_res + noise (noise std 0.001).
    assert np.allclose(
        f.u_true - f.u_lin - f.u_res, 0.0, atol=5e-3
    )
    # Per-column residual/linear ratio stays within the weak-regime cap.
    col_ratio = (
        np.sqrt(np.mean(f.u_res ** 2, axis=1))
        / np.sqrt(np.mean(f.u_lin ** 2, axis=1))
    )
    assert np.max(col_ratio) <= 0.15 + 1e-9


def test_split_disjoint(tmp_path):
    f = _fields(tmp_path)
    assert not np.intersect1d(f.train_cols, f.test_cols).size
    assert len(f.train_cols) + len(f.test_cols) == len(f.x)


def test_point_dataset_loads_real_fields(tmp_path):
    f = _fields(tmp_path)
    train = ResidualPointDataset(f, split="train", use_topography=True)
    assert train.input_dim == 3
    assert len(train) == train.features.shape[0]
    assert np.isfinite(train.features.numpy()).all()
    # Standardised target is zero-mean, unit-variance on the training split.
    assert np.isclose(train.target.mean(), 0.0, atol=1e-6)
    assert np.isclose(train.target.std(), 1.0, atol=1e-6)
