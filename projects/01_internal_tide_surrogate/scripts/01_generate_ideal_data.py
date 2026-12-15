"""Stage 0: generate the idealised paired dataset (linear vs nonlinear truth)."""
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))

import numpy as np

from celt_resnn.config import IdealDataConfig
from celt_resnn.data.ideal import generate_fields, save_dataset


def main() -> None:
    cfg = IdealDataConfig()
    fields = generate_fields(cfg)
    out_dir = os.path.join(ROOT, "data", "ideal")
    paths = save_dataset(fields, cfg, out_dir)

    n_water = int(fields.water_mask.sum())
    print("Topography      :", cfg.topography)
    print("Grid (nx x nz)  :", cfg.nx, "x", cfg.nz)
    print("Water points    :", n_water)
    print("Train columns   :", len(fields.train_cols))
    print("Test columns    :", len(fields.test_cols))
    print("|u_lin| max     :", np.nanmax(np.abs(fields.u_lin)))
    print("|u_res| max     :", np.nanmax(np.abs(fields.u_res)))
    print("Saved npz       :", paths["npz"])
    print("Saved csv       :", paths["csv"])


if __name__ == "__main__":
    main()
