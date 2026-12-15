"""Tests for the idealised paired dataset and the PyTorch point dataset."""
import numpy as np

from celt_resnn.config import IdealDataConfig
from celt_resnn.data.ideal import generate_fields
from celt_resnn.data.dataset import ResidualPointDataset


def _fields():
    return generate_fields(IdealDataConfig(nx=80, nz=60))


def test_residual_identity():
    f = _fields()
    # u_res is defined as u_true - u_lin over the water column.
    xi, zi = np.where(f.water_mask)
    assert np.allclose(
        f.u_res[xi, zi], f.u_true[xi, zi] - f.u_lin[xi, zi], atol=1e-12
    )


def test_seabed_is_nan():
    f = _fields()
    seabed = ~f.water_mask
    for arr in (f.u_lin, f.u_true, f.u_res):
        assert np.all(np.isnan(arr[seabed]))
    assert np.all(np.isfinite(arr[f.water_mask]))


def test_split_disjoint():
    f = _fields()
    assert not np.intersect1d(f.train_cols, f.test_cols).size
    assert len(f.train_cols) + len(f.test_cols) == len(f.x)


def test_point_dataset_dims_and_standardisation():
    cfg = IdealDataConfig(nx=80, nz=60)
    f = generate_fields(cfg)
    train = ResidualPointDataset(f, split="train", use_topography=True)
    test = ResidualPointDataset(
        f, split="test", use_topography=True, res_stats=train.res_stats
    )
    assert train.input_dim == 3
    assert len(train) == train.features.shape[0]
    # Standardised target ~ zero mean, unit variance on the training split.
    assert np.isclose(train.target.mean(), 0.0, atol=1e-6)
    assert np.isclose(train.target.std(), 1.0, atol=1e-6)
    # Test split reuses the exact training statistics.
    assert test.res_mean == train.res_mean and test.res_std == train.res_std
    # Every point maps to a valid water location.
    assert f.water_mask[train.xi, train.zi].all()


def test_grid_indices_cover_water():
    f = _fields()
    ds = ResidualPointDataset(f, split="all", use_topography=False)
    xi, zi = ds.grid_indices()
    assert len(xi) == int(f.water_mask.sum())
    assert ds.full_grid_features().shape[1] == ds.input_dim
