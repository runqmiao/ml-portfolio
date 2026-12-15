"""Stage 2 (reporting): compare MLP and SIREN metrics on the held-out section."""
import json
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
MET = os.path.join(ROOT, "outputs", "metrics")


def load(name: str) -> dict:
    with open(os.path.join(MET, f"{name}_metrics.json"), encoding="utf-8") as fh:
        return json.load(fh)


def main() -> None:
    rows = []
    for name in ("mlp", "siren"):
        path = os.path.join(MET, f"{name}_metrics.json")
        if not os.path.exists(path):
            print(f"[skip] {name} metrics not found; run {name} first.")
            continue
        m = load(name)
        h = m["held_out_section"]
        rows.append((name, h["linear"]["rmse"], h["corrected"]["rmse"],
                     h["linear"]["r2"], h["corrected"]["r2"]))

    if not rows:
        return

    header = f"{'model':8s} {'RMSE lin':>10s} {'RMSE corr':>10s} {'R2 lin':>9s} {'R2 corr':>9s}"
    print(header)
    print("-" * len(header))
    for name, rl, rc, ql, qc in rows:
        print(f"{name:8s} {rl:10.4f} {rc:10.4f} {ql:9.4f} {qc:9.4f}")


if __name__ == "__main__":
    main()
