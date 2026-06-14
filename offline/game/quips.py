"""
Post-train callout quip selector for the Model Progression game.

Routes a dataset-specific Twain-flavored quip based on game context and
metric deltas, then prepends a verbatim grounded line with the hard numbers.
The grounded prefix is always first: "{ModelLabel}: ΔF1 +x, [ΔCost +y,] ΔAcc +z".
After that comes one sentence selected from the dataset's quips bucket.

Cost delta routing adds three extra buckets for cost-showing datasets:
  rose_large_mixed  — F1 up large, but cost also rose
  rose_small_mixed  — F1 up small, but cost also rose
  flat_cost_down    — F1 flat, cost improved

Priority order: trap > threshold_lever > cost_lever > baseline_first > delta.

Typical usage after a successful train::

    flags = quip_flags(state.trained, model_id, trap_fired=False,
                       show_cost=REGISTRY[dataset].show_cost)
    msg   = pick_quip(dataset["quips"], prev_result, curr_result,
                      model_label=MODELS[model_id].label, **flags)
"""
from __future__ import annotations

import random
from pathlib import Path

import yaml

from .engine import ModelResult
from .flow import ModelID


# ── Routing constants ─────────────────────────────────────────────────────────

_CONFIG = Path(__file__).parent / "config.yaml"

# Cost-aware variants: first time one of these is trained → cost_lever bucket.
_PHASE2_COST_MODELS: frozenset[ModelID] = frozenset({
    ModelID.TREE_BALANCED,
    ModelID.RF_BALANCED,
})


def _load_thresholds() -> tuple[float, float]:
    with open(_CONFIG, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    qc = cfg.get("quip_config", {})
    return qc.get("f1_large_threshold", 0.10), qc.get("f1_small_threshold", 0.01)


_F1_LARGE, _F1_SMALL = _load_thresholds()


# ── Internal helpers ──────────────────────────────────────────────────────────

def _prefix_line(
    model_label: str,
    prev: ModelResult | None,
    curr: ModelResult,
    show_cost: bool,
) -> str:
    """Grounded metric prefix always prepended before the quip sentence.

    Order: Acc, F1, [Cost]. No delta symbol — changes shown as signed %.
    F1/Acc change is absolute (percentage-point); cost change is relative %.
    First model (prev is None) shows absolute values instead of deltas.
    """
    if prev is None:
        parts = [
            f"Acc {curr.accuracy*100:.0f}%",
            f"F1 {curr.macro_f1*100:.0f}%",
        ]
        if show_cost:
            parts.append(f"Cost {curr.real_cost:.0f}")
        return f"{model_label}: {', '.join(parts)}"

    d_acc  = (curr.accuracy  - prev.accuracy)  * 100
    d_f1   = (curr.macro_f1  - prev.macro_f1)  * 100
    prev_cost_safe = prev.real_cost if abs(prev.real_cost) > 1e-6 else 1e-6
    d_cost_pct = (curr.real_cost - prev.real_cost) / abs(prev_cost_safe) * 100

    parts = [
        f"Acc {d_acc:+.0f}%",
        f"F1 {d_f1:+.0f}%",
    ]
    if show_cost:
        parts.append(f"Cost {d_cost_pct:+.0f}%")
    return f"{model_label}: {', '.join(parts)}"


def _route_bucket(
    prev: ModelResult | None,
    curr: ModelResult | None,
    *,
    trap_fired: bool,
    is_first: bool,
    is_cost_lever: bool,
    is_threshold_lever: bool,
    show_cost: bool,
) -> str:
    """Priority order: trap > threshold_lever > cost_lever > baseline_first > delta.

    When show_cost is True, cost delta is used to split rose and flat buckets:
      rose_*_mixed when F1 rose but cost worsened; flat_cost_down when cost
      improved despite flat F1. This requires prev and curr to be non-None.
    """
    if trap_fired:
        return "trap"
    if is_threshold_lever:
        return "threshold_lever"
    if is_cost_lever:
        return "cost_lever"
    if is_first:
        return "baseline_first"
    if curr is None:
        return "rose_small"  # safe fallback; shouldn't occur outside traps
    delta = (curr.macro_f1 - prev.macro_f1) if prev is not None else curr.macro_f1
    if delta >= _F1_LARGE:
        if show_cost and prev is not None and curr.real_cost > prev.real_cost:
            return "rose_large_mixed"
        return "rose_large"
    if delta >= _F1_SMALL:
        if show_cost and prev is not None and curr.real_cost > prev.real_cost:
            return "rose_small_mixed"
        return "rose_small"
    if delta > -_F1_SMALL:
        if show_cost and prev is not None and curr.real_cost < prev.real_cost:
            return "flat_cost_down"
        return "flat"
    return "fell"


# ── Public API ────────────────────────────────────────────────────────────────

def quip_flags(
    prev_trained: list[ModelID],
    new_model: ModelID,
    *,
    trap_fired: bool = False,
    threshold_just_used: bool = False,
    show_cost: bool = True,
) -> dict:
    """Compute routing flags for pick_quip from game-state primitives.

    Args:
        prev_trained: state.trained *before* this action (unmodified list).
        new_model: the model being trained or that triggered a trap.
        trap_fired: True when apply_train returned a Trap instead of new state.
        threshold_just_used: True on the first threshold adjustment by the player.
        show_cost: True when the dataset exposes cost sliders and cost metric.

    Returns:
        Keyword-argument dict ready to unpack into pick_quip(**flags).
    """
    return {
        "trap_fired":         trap_fired,
        "is_first":           len(prev_trained) == 0,
        "is_cost_lever":      (
            show_cost
            and new_model in _PHASE2_COST_MODELS
            and not any(m in _PHASE2_COST_MODELS for m in prev_trained)
        ),
        "is_threshold_lever": threshold_just_used,
        "show_cost":          show_cost,
    }


def pick_quip(
    dataset_quips: dict,
    prev: ModelResult | None,
    curr: ModelResult | None,
    *,
    model_label: str = "",
    trap_fired: bool = False,
    is_first: bool = False,
    is_cost_lever: bool = False,
    is_threshold_lever: bool = False,
    show_cost: bool = True,
) -> str:
    """Draw and format a post-action callout quip.

    Args:
        dataset_quips: the ``quips`` sub-dict from this dataset's YAML entry.
        prev: ModelResult of the model in focus before this action; None if first.
        curr: ModelResult of the newly trained model; None when trap_fired.
        model_label: human-readable name of the model or action, used only in
            the grounded prefix line. Does not affect quip routing.
        trap_fired / is_first / is_cost_lever / is_threshold_lever / show_cost:
            routing flags — build these via quip_flags() to avoid duplicating
            the logic.

    Returns:
        ``"{prefix}  {quip sentence}"`` for successful trains, or just the
        quip sentence for trap events (no results to report).
        Returns an empty string if the quips dict has no entry for the bucket.
    """
    bucket   = _route_bucket(
        prev, curr,
        trap_fired=trap_fired, is_first=is_first,
        is_cost_lever=is_cost_lever, is_threshold_lever=is_threshold_lever,
        show_cost=show_cost,
    )
    variants = dataset_quips.get(bucket)
    if not variants:
        return ""
    quip = random.choice(variants)
    if trap_fired or curr is None:
        return quip
    prefix = _prefix_line(model_label, prev, curr, show_cost)
    return f"{prefix}  {quip}"
