"""Generate site/data/anomaly_detection.json: the four fixed scenarios.

Each scenario's IsolationForest scores + z-score stats are precomputed at import
(no user input). The demo's own z-score threshold / IF percentile sliders work
off these committed arrays, so the data is committed verbatim (category 3).

Run when the recipe changes:

    .venv/Scripts/python.exe tools/gen_anomaly_detection.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))  # offline/, to import compute

from compute.anomaly_detection import _SCENARIOS

OUT = Path(__file__).parent.parent / "site" / "data" / "anomaly_detection.json"


def main() -> None:
    OUT.write_text(json.dumps(_SCENARIOS))
    print(f"wrote {OUT} ({OUT.stat().st_size} bytes, scenarios={list(_SCENARIOS)})")


if __name__ == "__main__":
    main()
