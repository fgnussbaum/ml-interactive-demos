"""Generate site/data/decision_tree.json for the decision-tree demo.

The demo's inputs are fully finite (depth 1..5, 6 feature pairs, fixed penguins),
so everything is precomputed offline with the exact backend sklearn code:

  - scatter:     penguins points + class/island metadata
  - byDepth:     per depth, the tree SVG, train/test acc, importances, report, CMs
  - rf:          the single RandomForest's stats + forest grid
  - boundaries:  per (pair, depth) decision-tree grids + per-pair RF grid, as
                 class-index strings rendered client-side as Plotly heatmaps

This is what lets matplotlib / dtreeviz / seaborn leave the runtime (they are
used only here, offline). Run when the recipe changes:

    .venv/Scripts/python.exe tools/gen_decision_tree.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier

sys.path.insert(0, str(Path(__file__).parent))  # offline/, to import compute

from compute.decision_tree import (
    _X_all, _X_train, _y_train, scatter, train, train_rf, TrainRequest,
)

OUT = Path(__file__).parent.parent / "site" / "data" / "decision_tree.json"

PAIRS = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
MAX_DEPTH = 5
GRID_N = 70


def _by_depth() -> dict:
    out = {}
    for d in range(1, MAX_DEPTH + 1):
        r = train(TrainRequest(max_depth=d))
        deep = r.depths[-1]
        out[str(d)] = {
            "tree_src": deep.tree_src,
            "train_acc": deep.train_acc,
            "test_acc": deep.test_acc,
            "feature_importances": r.feature_importances,
            "report": r.report,
            "train_confusion_matrix": r.train_confusion_matrix,
            "test_confusion_matrix": r.test_confusion_matrix,
        }
    return out


def _rf() -> dict:
    r = train_rf()
    return {
        "train_acc": r.train_acc,
        "test_acc": r.test_acc,
        "feature_importances": r.feature_importances,
        "report": r.report,
        "forest_grid": r.forest_grid,
    }


def _boundaries() -> dict:
    data = []
    for col, row in PAIRS:
        Xp = _X_train[:, [col, row]]
        xa, ya = _X_all[:, col], _X_all[:, row]
        mx = (xa.max() - xa.min()) * 0.05
        my = (ya.max() - ya.min()) * 0.05
        gx = np.linspace(xa.min() - mx, xa.max() + mx, GRID_N)
        gy = np.linspace(ya.min() - my, ya.max() + my, GRID_N)
        GX, GY = np.meshgrid(gx, gy)
        grid = np.column_stack([GX.ravel(), GY.ravel()])  # column order [feature_x, feature_y]

        dt_grids = []
        for d in range(1, MAX_DEPTH + 1):
            dt = DecisionTreeClassifier(max_depth=d, random_state=42).fit(Xp, _y_train)
            dt_grids.append("".join(str(int(v)) for v in dt.predict(grid)))
        rf = RandomForestClassifier(n_estimators=100, random_state=42).fit(Xp, _y_train)
        rf_flat = "".join(str(int(v)) for v in rf.predict(grid))

        data.append({
            "gx": [round(float(v), 4) for v in gx],
            "gy": [round(float(v), 4) for v in gy],
            "dt": dt_grids,
            "rf": rf_flat,
        })
    return {"grid_n": GRID_N, "data": data}


def main() -> None:
    s = scatter()
    payload = {
        "scatter": {
            "scatter": s.scatter,
            "class_names": s.class_names,
            "class_colors": s.class_colors,
            "island_names": s.island_names,
        },
        "byDepth": _by_depth(),
        "rf": _rf(),
        "boundaries": _boundaries(),
    }
    OUT.write_text(json.dumps(payload))
    print(f"wrote {OUT} ({OUT.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
