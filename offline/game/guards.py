"""
Guard callables for the model progression game.

Each guard is a predicate over GameState (typed as Any to avoid a circular
import with flow.py). Guards access only the fields trained,
eval_config.metrics, model_config.model_id, and thresholds — all duck-typed
safely.
"""
from __future__ import annotations

from typing import Any, Callable

Guard = Callable[[Any], bool]


def _trained(model_id: str) -> Guard:
    """Return a guard that passes when model_id is in the training history."""
    return lambda s: model_id in s.trained


# Exported dict; flow.py merges this with model-lookup-dependent guards.
BASE_GUARDS: dict[str, Guard] = {
    "always":          lambda s: True,
    "has_baseline":    _trained("baseline"),
    "has_stump":       _trained("stump"),
    "has_tree_d4":     _trained("tree_d4"),
    "has_rf":          _trained("random_forest"),
    "has_knn":         _trained("knn"),
    "has_logreg":          _trained("logreg"),
    "has_logreg_balanced": _trained("logreg_balanced"),
    # Gate for MLP: all other phase-3 models explored first.
    "has_all_other_models": lambda s: all(
        m in s.trained for m in ("knn", "logreg", "logreg_balanced")
    ),
    # Milestone: any non-tree model family explored.
    "has_other_family": lambda s: any(
        m in s.trained for m in ("knn", "logreg", "logreg_balanced", "mlp")
    ),
    # StrEnum members compare equal to their string values, so "cost" in metrics works.
    "has_cost_metric": lambda s: "cost" in s.eval_config.metrics,
    "has_f1_metric":   lambda s: "f1"   in s.eval_config.metrics,
    "has_any_trained": lambda s: len(s.trained) > 0,
    # Scoring milestones: a cost-aware forest trained, and the threshold lever
    # actually engaged (some model has a non-default threshold stored).
    "has_cost_aware":  lambda s: "rf_balanced" in s.trained,
    "has_tuned_threshold": lambda s: any(abs(v - 0.5) > 1e-9 for v in s.thresholds.values()),
    # Milestone 3: tried at least one improvement lever beyond the basic ladder —
    # any phase-2/3 variant (balanced, cost-weight, other family) or threshold tuning.
    "has_any_remedy": lambda s: (
        any(m in s.trained for m in (
            "tree_balanced", "rf_balanced",
            "knn", "logreg", "logreg_balanced",
        ))
        or any(abs(v - 0.5) > 1e-9 for v in s.thresholds.values())
    ),
    # Console-game gate: RF trained AND cost metric visible.
    "phase2_unlocked": lambda s: (
        "random_forest" in s.trained
        and "cost" in s.eval_config.metrics
    ),
    # EDA milestone: user explored at least one feature distribution (browser only;
    # always False in the console game since there is no EDA panel there).
    "has_eda_feature": lambda s: getattr(s, "eda_feature_inspected", False),
}
