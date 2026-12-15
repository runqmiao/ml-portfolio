"""Tests for topography and water-column masking."""
import numpy as np

from celt_resnn.config import IdealDataConfig
from celt_resnn.data.topography import build_grid, build_topography, water_mask


def test_grid_shapes():
    cfg = IdealDataConfig()
    x, z = build_grid(cfg)
    assert x.shape == (cfg.nx,)
    assert z.shape == (cfg.nz,)
    assert x[0] == 0.0 and x[-1] == cfg.Lx


def test_ridge_depth_bounds():
    cfg = IdealDataConfig(topography="ridge")
    x, _ = build_grid(cfg)
    h = build_topography(x, cfg)
    assert h.shape == x.shape
    # No grid point is guaranteed to sit exactly on the ridge centre, so the
    # discrete crest depth approaches (but may slightly exceed) h_shallow;
    # likewise the deepest point approaches h_deep. Use discretisation-aware
    # tolerances rather than exact equality.
    assert np.isclose(h.min(), cfg.h_shallow, atol=1.0)
    assert np.isclose(h.max(), cfg.h_deep, atol=1.0)
    assert np.all(h > 0.0)
    # A finer grid brings the crest depth closer to the exact target.
    fine = IdealDataConfig(topography="ridge", nx=2000)
    fx, _ = build_grid(fine)
    assert np.isclose(build_topography(fx, fine).min(), fine.h_shallow, atol=0.05)


def test_slope_monotonic():
    cfg = IdealDataConfig(topography="slope")
    x, _ = build_grid(cfg)
    h = build_topography(x, cfg)
    assert np.all(np.diff(h) >= 0.0)


def test_water_mask_consistency():
    cfg = IdealDataConfig(topography="ridge")
    x, z = build_grid(cfg)
    h = build_topography(x, cfg)
    mask = water_mask(h, z)
    assert mask.shape == (cfg.nx, cfg.nz)
    assert mask.dtype == bool
    # The surface point (z=0) is always water; the deepest point over the
    # ridge crest lies inside the seabed.
    assert mask[:, 0].all()
    crest_col = int(np.argmin(h))
    assert not mask[crest_col, -1]
    # Mask rule must agree with the direct z < h comparison.
    expected = z[None, :] < h[:, None]
    assert np.array_equal(mask, expected)
