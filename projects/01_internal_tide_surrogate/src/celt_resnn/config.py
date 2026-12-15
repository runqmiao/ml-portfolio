"""
Global configuration for the CELT residual-correction project.

All tunable parameters are centralised here so that every experiment is
fully reproducible from a single, version-controllable Python object.
``dataclasses`` are used instead of YAML to avoid an extra runtime
dependency while keeping strong typing and IDE autocompletion.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Optional, Union
import json


# ---------------------------------------------------------------------------
# Domain / topography / physics
# ---------------------------------------------------------------------------
@dataclass
class IdealDataConfig:
    """Configuration for the synthetic (idealised) paired dataset."""

    # ---- Horizontal / vertical domain ----
    Lx: float = 60_000.0                 # domain length [m]
    nx: int = 240                        # number of horizontal grid points
    nz: int = 120                        # number of vertical grid points

    # ---- Topography ----
    # One of: "ridge" (submerged Gaussian ridge), "slope" (monotonic ramp),
    # "flat" (constant depth, for sanity checks).
    topography: str = "ridge"
    h_deep: float = 1_000.0              # offshore / reference depth [m]
    h_shallow: float = 300.0             # crest / onshore depth [m]
    ridge_x0: float = 0.5                # ridge centre as fraction of Lx
    ridge_width: float = 0.12            # ridge width (Gaussian sigma) as fraction of Lx

    # ---- Linear internal tide (mode-1) ----
    U0: float = 0.15                     # velocity amplitude scale [m/s]
    wavelength: float = 20_000.0        # mode-1 horizontal wavelength [m]
    omega: float = 1.4e-4                # M2 tidal frequency [rad/s]

    # ---- Weakly-nonlinear correction (KdV-style parametric truth) ----
    # epsilon is the reference nonlinearity at the deep (h_deep) column.
    # The depth gain (h_deep/h)^p then raises it over the shoal; with the
    # defaults the local nonlinearity stays within ~[0.08, 0.27], i.e. inside
    # the weakly-nonlinear regime (a/h << 1, practically below ~0.3).
    epsilon: float = 0.08                # reference nonlinearity amplitude a/h
    harmonic2_amp: float = 0.55          # relative weight of the 2nd harmonic
    steepening_amp: float = 0.35         # weight of phase (front-steepening) term
    shallow_gain_p: float = 1.0          # exponent of depth-based nonlinear gain
    add_near_bottom: bool = True         # extra topographically-trapped shear
    near_bottom_amp: float = 0.25        # weight of near-bottom shear term
    noise_std: float = 0.001             # Gaussian observation noise [m/s] (~1 mm/s, ADCP-grade)

    # ---- Train / test split ----
    # Held-out *independent sections* are narrow vertical transect blocks
    # placed across the domain and surrounded by training columns. The
    # evaluation therefore measures spatial interpolation — the core
    # "sparse transects -> whole domain" capability. Narrow blocks keep every
    # test point close to a trained column, avoiding the unstable behaviour in
    # the middle of a wide, data-free gap.
    n_test_sections: int = 5             # number of held-out transect blocks
    section_width: int = 3               # columns per held-out block
    edge_margin_fraction: float = 0.08   # training-only margin on each side

    seed: int = 42

    def __post_init__(self) -> None:
        if self.topography not in {"ridge", "slope", "flat"}:
            raise ValueError(f"Unknown topography: {self.topography}")
        if self.n_test_sections < 1:
            raise ValueError("n_test_sections must be >= 1.")
        if self.section_width < 1:
            raise ValueError("section_width must be >= 1.")


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
@dataclass
class TrainConfig:
    """Configuration for model optimisation."""

    model_type: str = "mlp"              # "mlp" or "siren"
    hidden_layers: int = 5
    hidden_features: int = 128
    use_topography_feature: bool = True  # feed local depth h as extra input

    epochs: int = 600
    batch_size: int = 4_096
    lr: float = 1.0e-3
    weight_decay: float = 1.0e-5
    lr_patience: int = 60
    lr_factor: float = 0.5
    seed: int = 42
    device: Optional[str] = None         # None -> auto (MPS if available, else CPU)

    # SIREN-specific. A moderate frequency (10) gives the most stable
    # interpolation across sparse transects; very high frequencies overshoot
    # in the gaps between training sections.
    siren_first_omega: float = 10.0
    siren_hidden_omega: float = 10.0

    def __post_init__(self) -> None:
        if self.model_type not in {"mlp", "siren"}:
            raise ValueError(f"Unknown model_type: {self.model_type}")


# ---------------------------------------------------------------------------
# Real-topography dataset
# ---------------------------------------------------------------------------
@dataclass
class RealDataConfig:
    """
    Configuration for building a paired dataset on a *real* CELT transect.

    The linear base is the genuine CELT complex amplitude (real topography,
    real stratification, multi-mode solution). The weak nonlinearity is still
    a parametric KdV-style residual derived from that real field (see
    ``data/real_topography.py``); only the nonlinear correction is synthetic.
    """

    # ---- Source CELT result (absolute path or relative to the project root)
    npz_path: str = "data/real/R06_results.npz"

    # ---- Downsampled working grid (keeps the laptop run fast) ----
    nx: int = 240
    nz: int = 120

    # ---- Sub-section selection ----
    # The default keeps the deep part of the transect (the shelf has very fine
    # horizontal striations that cannot be reconstructed from sparse sections).
    x_start_fraction: float = 0.42       # fraction of the full transect
    x_end_fraction: float = 1.0

    # ---- Spatial smoothing (Gaussian sigma, in grid cells) ----
    # Removes the fine CELT modal/Gibbs striations while retaining the
    # large-scale field (~79% of the energy at the default).
    smooth_sigma: float = 2.0

    # ---- Instantaneous snapshot phase omega*t [rad] ----
    phase: float = 0.0

    # ---- Weakly-nonlinear residual ----
    epsilon: float = 0.08                # reference nonlinearity strength
    shallow_gain_p: float = 1.0          # depth gain exponent (h_ref/h)^p
    steepening_amp: float = 0.35         # relative weight of self-advection
    harmonic2_amp: float = 0.55          # relative weight of the 2nd harmonic
    near_bottom_amp: float = 0.25        # relative weight of near-bottom shear
    noise_std: float = 0.001             # Gaussian observation noise [m/s]

    # ---- Train / test split (same interpolation design as the ideal case) ----
    n_test_sections: int = 5
    section_width: int = 3
    edge_margin_fraction: float = 0.08

    seed: int = 42

    def __post_init__(self) -> None:
        if self.nx < 10 or self.nz < 10:
            raise ValueError("nx and nz must be >= 10.")
        if not (0.0 <= self.x_start_fraction < self.x_end_fraction <= 1.0):
            raise ValueError("Require 0 <= x_start < x_end <= 1.")
        if self.smooth_sigma < 0.0:
            raise ValueError("smooth_sigma must be >= 0.")
        if self.n_test_sections < 1 or self.section_width < 1:
            raise ValueError("n_test_sections and section_width must be >= 1.")


# ---------------------------------------------------------------------------
# Top-level experiment
# ---------------------------------------------------------------------------
@dataclass
class ExperimentConfig:
    data: Union[IdealDataConfig, RealDataConfig] = field(default_factory=IdealDataConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    run_name: str = "ideal_demo"

    def to_dict(self) -> dict:
        return asdict(self)

    def save_json(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(self.to_dict(), fh, indent=2, ensure_ascii=False)
