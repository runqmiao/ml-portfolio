"""
Stage: residual correction on a *real* CELT transect.

The linear base is the genuine CELT solution (real topography, real
stratification, multi-mode); the weak nonlinearity is a parametric residual
derived from that field (see ``data/real_topography.py``). This script builds
the paired dataset once, then trains and evaluates the MLP and SIREN using the
same end-to-end pipeline as the idealised demo.
"""
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))

from celt_resnn.config import ExperimentConfig, RealDataConfig, TrainConfig
from celt_resnn.data.real_topography import generate_real_fields, save_real_npz
from celt_resnn.pipeline import run_pipeline


def main() -> None:
    real_cfg = RealDataConfig()

    # Build the real paired dataset once (gitignored; regenerated locally).
    npz_path = os.path.join(ROOT, "data", "real", "real_paired.npz")
    if not os.path.exists(npz_path):
        fields = generate_real_fields(real_cfg, project_root=ROOT)
        save_real_npz(fields, npz_path)
        print(f"[real] built paired dataset: {npz_path}")

    # MLP on the real transect.
    mlp = ExperimentConfig(
        data=real_cfg,
        train=TrainConfig(model_type="mlp", epochs=1000, lr=1.0e-3),
        run_name="real_mlp",
    )
    run_pipeline(mlp, ROOT, npz_path=npz_path)

    # SIREN on the real transect.
    siren = ExperimentConfig(
        data=real_cfg,
        train=TrainConfig(model_type="siren", epochs=1000, lr=1.0e-3,
                          siren_first_omega=10.0, siren_hidden_omega=10.0),
        run_name="real_siren",
    )
    run_pipeline(siren, ROOT, npz_path=npz_path)

    print("\nReal-topography runs complete. See outputs/metrics and outputs/figures.")


if __name__ == "__main__":
    main()
