"""Generate site/data/kmeans.json: the five datasets plus their elbow and
silhouette curves.

Reuses the exact datasets and sklearn-computed curves from
backend.demos.kmeans (make_blobs/make_moons + KMeans n_init=5). These are fixed
presets with no in-demo regeneration. The step-through k-means run itself is
ported to client-side JS in the demo.

Run when the recipe changes:

    .venv/Scripts/python.exe tools/gen_kmeans.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))  # offline/, to import compute

from compute.kmeans import _BEST_K, _DATASETS, _ELBOW, _SILHOUETTE

OUT = Path(__file__).parent.parent / "site" / "data" / "kmeans.json"


def main() -> None:
    data = {}
    for name, X in _DATASETS.items():
        data[name] = {
            "points": [[round(float(x), 6), round(float(y), 6)] for x, y in X],
            "elbow_inertia": [round(float(v), 4) for v in _ELBOW[name]],
            "silhouette_scores": [
                None if s is None else round(float(s), 6) for s in _SILHOUETTE[name]
            ],
            "best_k_elbow": _BEST_K[name]["elbow"],
            "best_k_silhouette": _BEST_K[name]["silhouette"],
        }
    OUT.write_text(json.dumps(data))
    print(f"wrote {OUT} ({OUT.stat().st_size} bytes, datasets={list(data)})")


if __name__ == "__main__":
    main()
