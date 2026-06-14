"""Generate site/data/gradient_descent.json from the seaborn 'tips' dataset.

Exports only the irreducible data: the standardised total_bill (x) and the
tip_rate (y). All derived quantities (OLS fit, loss curve, MSE contour, GD
trajectory) are computed client-side in the demo, so they are not stored here.

Run when the data recipe changes:

    .venv/Scripts/python.exe tools/gen_gradient_descent.py
"""
from __future__ import annotations

import json
from pathlib import Path

import seaborn as sns

OUT = Path(__file__).parent.parent / "site" / "data" / "gradient_descent.json"


def main() -> None:
    df = sns.load_dataset("tips")
    x_raw = df["total_bill"].to_numpy(dtype=float)
    y = (df["tip"] / df["total_bill"]).to_numpy(dtype=float)
    x = (x_raw - x_raw.mean()) / x_raw.std()  # ddof=0, matches the old backend

    data = {
        "x_data": [round(float(v), 6) for v in x],
        "y_data": [round(float(v), 6) for v in y],
    }
    OUT.write_text(json.dumps(data))
    print(f"wrote {OUT} ({OUT.stat().st_size} bytes, n={len(x)})")


if __name__ == "__main__":
    main()
