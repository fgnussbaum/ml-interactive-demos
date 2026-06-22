"""Generate site/data/classification_metrics.json: the three fixed probability datasets.

Reuses the exact generators and seeds from compute.classification, so the
committed data is identical to what the old API served. These are tuned presets
with no in-demo regeneration, hence committed rather than re-drawn client-side.

Run when the recipe changes:

    .venv/Scripts/python.exe tools/gen_classification.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))  # offline/, to import compute

from compute.classification import _DATASETS

OUT = Path(__file__).parent.parent / "site" / "data" / "classification_metrics.json"


def main() -> None:
    data = {
        name: {
            "probs": [round(float(p), 6) for p in probs],
            "labels": [int(v) for v in labels],
        }
        for name, (probs, labels) in _DATASETS.items()
    }
    OUT.write_text(json.dumps(data))
    print(f"wrote {OUT} ({OUT.stat().st_size} bytes, datasets={list(data)})")


if __name__ == "__main__":
    main()
