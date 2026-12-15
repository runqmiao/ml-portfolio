"""One-command end-to-end demo: data -> MLP -> SIREN, with metrics and figures."""
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))

from celt_resnn.config import ExperimentConfig, IdealDataConfig, TrainConfig
from celt_resnn.data.ideal import generate_fields, save_dataset
from celt_resnn.pipeline import run_pipeline


def main() -> None:
    data_cfg = IdealDataConfig()

    # Stage 0: ensure the paired dataset exists.
    data_dir = os.path.join(ROOT, "data", "ideal")
    if not os.path.exists(os.path.join(data_dir, "ideal_paired.npz")):
        save_dataset(generate_fields(data_cfg), data_cfg, data_dir)

    # Stage 1: MLP.
    mlp = ExperimentConfig(
        data=data_cfg,
        train=TrainConfig(model_type="mlp", epochs=1000, lr=1.0e-3),
        run_name="mlp",
    )
    run_pipeline(mlp, ROOT)

    # Stage 2: SIREN.
    siren = ExperimentConfig(
        data=data_cfg,
        train=TrainConfig(model_type="siren", epochs=1000, lr=1.0e-3,
                          siren_first_omega=10.0, siren_hidden_omega=10.0),
        run_name="siren",
    )
    run_pipeline(siren, ROOT)

    print("\nAll runs complete. See outputs/metrics and outputs/figures.")


if __name__ == "__main__":
    main()
