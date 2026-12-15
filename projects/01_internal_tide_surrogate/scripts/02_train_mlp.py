"""Stage 1: train the baseline MLP residual network."""
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))

from celt_resnn.config import ExperimentConfig, IdealDataConfig, TrainConfig
from celt_resnn.pipeline import run_pipeline


def main() -> None:
    data_cfg = IdealDataConfig()
    train_cfg = TrainConfig(
        model_type="mlp",
        epochs=1000,
        lr=1.0e-3,
        hidden_layers=5,
        hidden_features=128,
        use_topography_feature=True,
    )
    exp = ExperimentConfig(data=data_cfg, train=train_cfg, run_name="mlp")
    run_pipeline(exp, ROOT)


if __name__ == "__main__":
    main()
