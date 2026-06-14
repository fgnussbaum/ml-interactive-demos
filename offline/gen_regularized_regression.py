"""Generate site/data/regularized_regression.json: the coarse and fine sweeps.

Both /init (11 alphas) and /fine (101 alphas) are fixed Ridge/Lasso coefficient
paths on the diabetes dataset, with no user input. Committed verbatim
(category 3).

Run when the recipe changes:

    .venv/Scripts/python.exe tools/gen_regularized_regression.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))  # offline/, to import compute

from compute.regularized_regression import get_fine, get_init

OUT = Path(__file__).parent.parent / "site" / "data" / "regularized_regression.json"


def main() -> None:
    payload = {"init": get_init().model_dump(), "fine": get_fine().model_dump()}
    OUT.write_text(json.dumps(payload))
    print(f"wrote {OUT} ({OUT.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
