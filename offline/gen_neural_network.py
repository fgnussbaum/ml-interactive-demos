"""Generate site/data/neural_network.json: the fixed 2-D datasets.

The MLP playground computes everything client-side already, but it fetched its
toy datasets from the backend. Those are deterministic (seed 42) and used at
exactly two sizes — 120 (previews) and 200 (training) — across 7 shapes, so the
14 datasets are committed here, keyed "name:n" to match the demo's cache key.

Run when the recipe changes:

    .venv/Scripts/python.exe tools/gen_neural_network.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))  # offline/, to import compute

from compute.neural_network import _GENERATORS

OUT = Path(__file__).parent.parent / "site" / "data" / "neural_network.json"
SIZES = (120, 200)


def main() -> None:
    data = {}
    for name, gen in _GENERATORS.items():
        for n in SIZES:
            rng = np.random.default_rng(42)  # matches the backend's get_dataset
            X, y = gen(n, rng)
            data[f"{name}:{n}"] = {
                "X": [[round(float(a), 5), round(float(b), 5)] for a, b in X],
                "y": [int(v) for v in y],
            }
    OUT.write_text(json.dumps(data))
    print(f"wrote {OUT} ({OUT.stat().st_size} bytes, keys={len(data)})")


if __name__ == "__main__":
    main()
