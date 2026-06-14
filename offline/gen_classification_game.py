"""Generate site/data/classification_game.json for the classification game.

The game is stateless and its inputs are finite (a small model ladder, a 50-step
threshold grid, a 10-point k grid, fixed datasets, costs fixed at setup). Every
model trains independently of the cost sliders (the ratio-dependent cost-weight
models were dropped), so the expensive CV/test confusion matrices are committed
here and the demo computes accuracy / F1 / business cost / ship score live in JS
from those matrices plus the player's chosen costs.

Committed payload:
  config    — /config: model labels, node descriptions, trap messages
  datasets  — /datasets: picker metadata + derived class stats
  eda       — /eda per dataset
  graph     — flow nodes/transitions, scoring milestones, quip thresholds
  quips     — per-dataset quip text buckets
  results   — per dataset: per-model CV + test confusion matrices, threshold
              sweeps (cv + test CM per step), and the KNN k-curve

Run when the recipe or datasets change:

    .venv/Scripts/python.exe tools/gen_classification_game.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import confusion_matrix

sys.path.insert(0, str(Path(__file__).parent))  # offline/, to import compute/game

from compute.classification_game import get_config, get_datasets, get_eda, _engine
from game.datasets import REGISTRY
from game.engine import _K_GRID, _build_model, _apply_threshold
from game.flow import MODELS, NODES, SCORING, GLOBAL_ACTIONS, ModelID, EvalConfig
from game.quips import _F1_LARGE, _F1_SMALL

OUT = Path(__file__).parent.parent / "site" / "data" / "classification_game.json"
SWEEP_STEPS = 50


def _cm(y_true, y_pred, n_classes) -> list[list[int]]:
    return confusion_matrix(y_true, y_pred, labels=list(range(n_classes))).tolist()


def _fit_full(ds, model_id, knn_k):
    """Fit model_id on the full training split (cost args unused post-simplification)."""
    m = _build_model(model_id, len(ds.class_names), ds.positive_idx, 10.0, 1.0, knn_k=knn_k)
    m.fit(ds.X_train, ds.y_train)
    return m


def _model_block(eng, ds, model_id: ModelID, knn_k: int = 5) -> dict:
    n = len(ds.class_names)
    eval_cfg = EvalConfig()
    res = eng.train(model_id, eval_cfg, knn_k=knn_k)          # CV (cached)
    fitted = _fit_full(ds, model_id, knn_k)
    test_cm = _cm(ds.y_test, fitted.predict(ds.X_test), n)

    block = {"cv_cm": res.cm.tolist(), "test_cm": test_cm, "sweep": None}

    # Threshold sweep only for binary + tunable-threshold models.
    if n == 2 and MODELS[model_id].tunable_threshold:
        cv_rows, _ = eng.threshold_sweep(model_id, eval_cfg, n_steps=SWEEP_STEPS)
        if cv_rows:
            proba_test = fitted.predict_proba(ds.X_test)
            sweep = []
            for (t, _cost, _f1, _acc, cv_cm) in cv_rows:
                y_test_pred = _apply_threshold(proba_test, ds, t)
                sweep.append({"t": round(float(t), 4),
                              "cm": cv_cm,
                              "test_cm": _cm(ds.y_test, y_test_pred, n)})
            block["sweep"] = sweep
    return block


def _kcurve(eng, ds) -> list[dict]:
    n = len(ds.class_names)
    eval_cfg = EvalConfig()
    rows = []
    cv_rows, _ = eng.k_sweep(eval_cfg, k_grid=_K_GRID)
    cv_by_k = {k: cm for (k, _c, _f, _a, cm) in cv_rows}
    for k in _K_GRID:
        fitted = _fit_full(ds, ModelID.KNN, k)
        rows.append({"k": k,
                     "cv_cm": cv_by_k[k],
                     "test_cm": _cm(ds.y_test, fitted.predict(ds.X_test), n)})
    return rows


def _results(dataset_id: str) -> dict:
    eng = _engine(dataset_id)
    ds = eng.dataset
    excluded = set(REGISTRY[dataset_id].exclude_models)
    models = {}
    for mid in MODELS:
        if str(mid) in excluded:
            continue
        models[str(mid)] = _model_block(eng, ds, mid)
    return {
        "positive_idx": list(ds.positive_idx),
        "class_names": list(ds.class_names),
        "models": models,
        "kcurve": _kcurve(eng, ds),
    }


def _graph() -> dict:
    nodes = {}
    for nid, node in NODES.items():
        nodes[nid] = {
            "description": node.description,
            "model": str(node.model) if node.model else None,
            "train_transitions": [
                {"target": str(t.target_model), "guard": t.guard, "to": t.to,
                 "trap": t.trap_id, "offer": t.offer}
                for t in node.train_transitions
            ],
            "nav_transitions": [
                {"target": nv.target_node, "label": nv.label, "guard": nv.guard,
                 "trap": nv.trap_id, "offer": nv.offer}
                for nv in node.nav_transitions
            ],
        }
    return {
        "nodes": nodes,
        "scoring": {
            "milestones": [{"id": m.id, "label": m.label, "guard": m.guard, "points": m.points}
                           for m in SCORING.milestones],
            "trap_penalty": SCORING.trap_penalty,
            "clamp_min": SCORING.clamp_min,
            "clamp_max": SCORING.clamp_max,
        },
        "global_actions": [{"action": str(g.action), "guard": g.guard, "trap": g.trap_id}
                           for g in GLOBAL_ACTIONS],
        "quip_config": {"f1_large": _F1_LARGE, "f1_small": _F1_SMALL},
    }


def main() -> None:
    dataset_ids = list(REGISTRY.keys())
    payload = {
        "config":   get_config().model_dump(),
        "datasets": [d.model_dump() for d in get_datasets()],
        "graph":    _graph(),
        "eda":      {ds: get_eda(ds).model_dump() for ds in dataset_ids},
        "quips":    {ds: REGISTRY[ds].quips for ds in dataset_ids},
        "results":  {ds: _results(ds) for ds in dataset_ids},
    }
    OUT.write_text(json.dumps(payload))
    print(f"wrote {OUT} ({OUT.stat().st_size} bytes, datasets={dataset_ids})")


if __name__ == "__main__":
    main()
