"""Generate site/data/shapley.json: the single fixed Shapley payload.

The /init endpoint returns one blob precomputed at import (a GradientBoosting
model + exact SHAP values over the 2^4 coalitions). There is no user input, so
it is committed verbatim. Too heavy to recompute client-side, hence category 3.

Run when the recipe changes:

    .venv/Scripts/python.exe tools/gen_shapley.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))  # offline/, to import compute

from compute.shapley import _DATA

OUT = Path(__file__).parent.parent / "site" / "data" / "shapley.json"


def main() -> None:
    OUT.write_text(json.dumps(_DATA))
    print(f"wrote {OUT} ({OUT.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
