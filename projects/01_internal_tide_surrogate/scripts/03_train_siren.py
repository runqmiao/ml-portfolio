"""Stage 2: train the SIREN residual network for oscillatory fidelity."""
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))

from celt_resnn.config import ExperimentConfig, IdealDataConfig, TrainConfig
from celt_resnn.pipeline import run_pipeline


def main() -> None:
    data_cfg = IdealDataConfig()
    train_cfg = TrainConfig(
        model_type="siren",
        epochs=1000,
        lr=1.0e-3,
        hidden_layers=5,
        hidden_features=128,
        use_topography_feature=True,
        siren_first_omega=10.0,
        siren_hidden_omega=10.0,
    )
    exp = ExperimentConfig(data=data_cfg, train=train_cfg, run_name="siren")
    run_pipeline(exp, ROOT)


if __name__ == "__main__":
    main()
