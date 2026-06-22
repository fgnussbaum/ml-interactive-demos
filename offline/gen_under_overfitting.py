"""Generate site/data/under_overfitting.json: the fixed 100 points per scenario.

The /generate endpoint always drew its 100 points with a seed that depends only
on the scenario (not the split), so they are committed here in sampled order.
The demo splits them by train_pct, fits the polynomials, and regenerates the
variability resamples entirely client-side.

Run when the recipe changes:

    .venv/Scripts/python.exe tools/gen_overfitting.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))  # offline/, to import compute

from compute.overfitting import _SCENARIOS, _sample_split

OUT = Path(__file__).parent.parent / "site" / "data" / "under_overfitting.json"


def main() -> None:
    data = {}
    for name, cfg in _SCENARIOS.items():
        rng = np.random.default_rng(cfg["seed"])
        # train_pct=1.0 returns all 100 points (as "train") in sampled order.
        all_x, all_y, _, _ = _sample_split(cfg, rng, 1.0)
        data[name] = {
            "x": [round(float(v), 6) for v in all_x],
            "y": [round(float(v), 6) for v in all_y],
        }
    OUT.write_text(json.dumps(data))
    print(f"wrote {OUT} ({OUT.stat().st_size} bytes, scenarios={list(data)})")


if __name__ == "__main__":
    main()
