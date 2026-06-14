"""
Classification metrics — Venn-diagram bubble prototype.

Drafts a 2D scatter (orange squares = actual positive, blue circles = actual
negative) shaded by *predicted* class — inside the predicted-positive circle
reads as "predicted positive", outside as "predicted negative" (there's no
probability threshold here; the circle's boundary plays that role). Three
views — accuracy, precision, recall — mirror the frontend's hover grammar:
the metric's denominator ("universe") is outlined, its members get a hit-glow
or miss-ring, and everything outside fades, so TP/FP/FN/TN read directly off
the plot.

Run:  .venv/Scripts/python scripts/classification_metrics_venn.py
"""
from __future__ import annotations

from enum import StrEnum
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.collections import PathCollection
from matplotlib.figure import Figure
from matplotlib.patches import Circle, Patch, Rectangle

# ── Setup ─────────────────────────────────────────────────────────────────────
#%% Setup

_ROOT  = Path(__file__).parent.parent
PLOT_DIR  = _ROOT / "scripts" / "plots" / "classification_metrics"
PLOT_DIR.mkdir(parents=True, exist_ok=True)

POS_COLOR  = "#ff7f0e"   # orange — actual positive (square) / predicted-positive region
NEG_COLOR  = "#1f77b4"   # blue — actual negative (circle) / predicted-negative region
MISS_COLOR = "#d62728"   # red — "miss" ring: the wrong half of a metric's universe

CANVAS_BOUNDS = (0.08, 0.92)   # shared (x, y) plotting limits — also the "universe" for Total/TN
CANVAS_MARGIN = 0.001          # gap (data units) between the square and the axes' outer edge
MARKER_SIZE = 70               # scatter `s` for TP/FP/FN/TN points — change to resize all markers
LEGEND_FONT_SIZE = 13          # legend entry font size
LEGEND_MARGIN = 0.035          # gap (data units) between the legend box and the square's bottom edge
RNG_SEED = 7
SAVE_SVG = False               # set True to additionally export .svg previews (e.g. for the frontend)

# Per-category region-label nudges (dx, dy added to the category's point centroid)
# — see `_label_region`. Tuned for the BALANCED scenario's point layout; revisit
# if SCENARIO or the RNG seed changes the cluster geometry.
LABEL_OFFSET_TP = (0.0, -0.105)   # straight down, clear of the TP cluster
LABEL_OFFSET_FP = (0.05, -0.03)    # right + up, inside the predicted-positive circle, beside the FP points
LABEL_OFFSET_FN = (0.1, -0.12)     # right, clear of the predicted-positive circle

print(f"plots → {PLOT_DIR.resolve()}")

# ── Scenario selection ────────────────────────────────────────────────────────
#%% Scenario selection


class Scenario(StrEnum):
    BALANCED = "balanced"   # ~50/50 classes, moderate cluster overlap


SCENARIO = Scenario.BALANCED   # ← change only this line

# ── Scenario parameters ───────────────────────────────────────────────────────
#%% Scenario parameters

# ─ Balanced ─
BAL_N_POS, BAL_N_NEG = 28, 28
BAL_POS_CENTER, BAL_NEG_CENTER = (0.68, 0.64), (0.32, 0.38)
BAL_STD = 0.095

if SCENARIO == Scenario.BALANCED:
    n_pos, n_neg = BAL_N_POS, BAL_N_NEG
    pos_center, neg_center, std = BAL_POS_CENTER, BAL_NEG_CENTER, BAL_STD

print(f"scenario={SCENARIO}: n_pos={n_pos}, n_neg={n_neg}, std={std}")

# ── Generate data ─────────────────────────────────────────────────────────────
#%% Generate data

rng = np.random.default_rng(RNG_SEED)
pos_xy = rng.normal(pos_center, std, size=(n_pos, 2))
neg_xy = rng.normal(neg_center, std, size=(n_neg, 2))
X = np.vstack([pos_xy, neg_xy])
y_true = np.concatenate([np.ones(n_pos, dtype=bool), np.zeros(n_neg, dtype=bool)])

print(f"X shape: {X.shape}, positives: {int(y_true.sum())}, negatives: {int((~y_true).sum())}")

# ── Predicted-positive circle ─────────────────────────────────────────────────
#%% Define the predicted-positive circle — this script's "decision boundary"

# There's no probability threshold here — the toy classifier's decision
# boundary *is* a circle: inside it counts as "predicted positive", outside as
# "predicted negative". Anchored on the positive cluster, then offset towards
# the negative cluster, so it catches most positives plus a believable slice of
# negatives (FP) while clipping a few positives at its far edge (FN).
pos_anchor = pos_xy.mean(axis=0)
pos_spread = float(np.linalg.norm(pos_xy - pos_anchor, axis=1).max())
toward_neg = (neg_center - pos_anchor)
toward_neg = toward_neg / np.linalg.norm(toward_neg)
pred_center = pos_anchor + toward_neg * pos_spread * 0.55
pred_radius = pos_spread * 1.0

print(f"Predicted-positive circle: center={pred_center.round(2)}, radius={pred_radius:.3f}")

# ── Confusion-matrix membership ───────────────────────────────────────────────
#%% Derive confusion-matrix membership

in_pred = np.linalg.norm(X - pred_center, axis=1) <= pred_radius

tp = y_true & in_pred
fn = y_true & ~in_pred
fp = ~y_true & in_pred
tn = ~y_true & ~in_pred

precision = tp.sum() / max(tp.sum() + fp.sum(), 1)
recall    = tp.sum() / max(tp.sum() + fn.sum(), 1)
print(f"TP={tp.sum()}  FP={fp.sum()}  FN={fn.sum()}  TN={tn.sum()}")
print(f"precision={precision:.2f}  recall={recall:.2f}")

# ── Plot helpers ──────────────────────────────────────────────────────────────
#%% Plot helpers


def _setup_axes(ax: Axes) -> None:
    """Configure `ax` as a square, frame-free canvas with a faint outline marking the Total "universe"."""
    ax.set_xlim(CANVAS_BOUNDS[0] - CANVAS_MARGIN, CANVAS_BOUNDS[1] + CANVAS_MARGIN)
    ax.set_ylim(CANVAS_BOUNDS[0] - CANVAS_MARGIN, CANVAS_BOUNDS[1] + CANVAS_MARGIN)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)

    side = CANVAS_BOUNDS[1] - CANVAS_BOUNDS[0]
    ax.add_patch(Rectangle((CANVAS_BOUNDS[0], CANVAS_BOUNDS[0]), side, side,
                           fill=False, edgecolor="#bbbbbb", linewidth=1.0,
                           linestyle="--", zorder=1))


def _new_axes() -> tuple[Figure, Axes]:
    """Square, frame-free figure+axes pair — see `_setup_axes` for the canvas styling."""
    fig, ax = plt.subplots(figsize=(6, 6))
    _setup_axes(ax)
    return fig, ax


def _draw_predicted_regions(ax: Axes) -> None:
    """Tint the canvas by *predicted* class — inside the circle reads as
    "predicted positive", outside as "predicted negative" (mirrors the live
    demo's threshold-side shading; here the boundary is a circle, not a line)."""
    side = CANVAS_BOUNDS[1] - CANVAS_BOUNDS[0]
    ax.add_patch(Rectangle((CANVAS_BOUNDS[0], CANVAS_BOUNDS[0]), side, side,
                           facecolor=NEG_COLOR, edgecolor="none", alpha=0.07, zorder=0))
    ax.add_patch(Circle(pred_center, pred_radius, facecolor=POS_COLOR,
                        edgecolor="none", alpha=0.13, zorder=0.5))


def _label_region(ax: Axes, mask: np.ndarray, text: str, offset: tuple[float, float]) -> None:
    """Place a TP/FP/FN/TN tag near the centroid of the matching points, nudged by `offset` (dx, dy)."""
    if not mask.any():
        return
    cx, cy = X[mask].mean(axis=0)
    dx, dy = offset
    ax.text(cx + dx, cy + dy, text, ha="center", va="top", fontsize=11, fontweight="bold",
            color="#333333",
            bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="#999999", alpha=0.85))


print("plot helpers ready: _new_axes, _draw_predicted_regions, _label_region")

# ── Hover grammar & metric views ──────────────────────────────────────────────
#%% Hover grammar & metric views

# Universe halo / hit glow / miss ring / fade — the same grammar driving the
# frontend's metric-card hover: members of the metric's denominator ("universe")
# get an outcome ring (hit = counts toward the numerator, miss = the rest of
# that same universe); everything outside the universe fades to low opacity.


class MetricView(StrEnum):
    ACCURACY  = "accuracy"
    PRECISION = "precision"
    RECALL    = "recall"


VIEW_TITLES = {
    MetricView.ACCURACY:  "Accuracy = (TP + TN) / Total",
    MetricView.PRECISION: "Precision = TP / (TP + FP)",
    MetricView.RECALL:    "Recall = TP / (TP + FN)",
}

RING_SIZE = 150   # scatter `s` (marker-area units) — larger than MARKER_SIZE so rings encircle the markers


def _hover_overlay(category: str, view: MetricView) -> tuple[float, str | None]:
    """Opacity + ring kind for one confusion-matrix category under one metric view."""
    if view == MetricView.PRECISION:             # universe = P' = TP + FP
        if category == "TP": return 1.0, "hit"
        if category == "FP": return 1.0, "miss"
        return 0.15, None
    if view == MetricView.RECALL:                 # universe = P = TP + FN
        if category == "TP": return 1.0, "hit"
        if category == "FN": return 1.0, "miss"
        return 0.15, None
    # accuracy: universe = everyone — correct calls hit, wrong calls miss
    return (1.0, "hit") if category in ("TP", "TN") else (1.0, "miss")


def _draw_rings(ax: Axes, mask: np.ndarray, color: str, dashed: bool) -> None:
    """Halo ring around each masked point — solid glow for a hit, dashed for a miss."""
    if not mask.any():
        return
    ax.scatter(X[mask, 0], X[mask, 1], marker="o", s=RING_SIZE,
               facecolors="none", edgecolors=color, linewidths=2.0,
               linestyle=(0, (3, 2)) if dashed else "-", zorder=4)


# Accuracy mixes TP+TN hits (orange + blue) under one halo style, so on-canvas
# TP/FP/FN tags would be ambiguous there — its legend spells out the halo
# grammar generically instead. Precision/recall already tag TP/FP/FN directly
# on the canvas (see `_label_region` calls below), so they skip this entirely.
HALO_LEGEND_HIT  = ("hit",  "#555555")
HALO_LEGEND_MISS = ("miss", MISS_COLOR)


def _halo_legend_handles(ax: Axes) -> list[PathCollection]:
    """Two invisible halo-ring proxies (hit, miss) explaining the accuracy view's ring grammar."""
    (hit_label, hit_color), (miss_label, miss_color) = HALO_LEGEND_HIT, HALO_LEGEND_MISS
    return [
        ax.scatter([], [], marker="o", s=RING_SIZE, facecolors="none",
                   edgecolors=hit_color, linewidths=2.0, linestyle="-", label=hit_label),
        ax.scatter([], [], marker="o", s=RING_SIZE, facecolors="none",
                   edgecolors=miss_color, linewidths=2.0, linestyle=(0, (3, 2)), label=miss_label),
    ]


# Category → (mask, marker shape, base color, legend label). The label is set
# only on each shape's first category so TP/FN and FP/TN don't duplicate it.
CATEGORIES: list[tuple[str, np.ndarray, str, str, str | None]] = [
    ("TP", tp, "s", POS_COLOR, "actual positive"),
    ("FN", fn, "s", POS_COLOR, None),
    ("FP", fp, "o", NEG_COLOR, "actual negative"),
    ("TN", tn, "o", NEG_COLOR, None),
]


def _draw_view(ax: Axes, view: MetricView) -> None:
    """Draw one metric's universe — halo, hit/miss rings, fades, title, legend — onto `ax`.

    Shared by `render_view` (one view per figure) and `render_precision_recall`
    (both views side by side on one figure), so it leaves figure-level concerns
    (creating the canvas, `tight_layout`, saving) to its callers.
    """
    _draw_predicted_regions(ax)

    # Universe halo: outline the metric's denominator group. Precision's universe
    # is the predicted-positive circle (already shaded — emphasise its edge);
    # accuracy's is the whole canvas. Recall's universe (actual positive) has no
    # geometric boundary of its own — it's exactly the union of the hit/miss
    # squares drawn below, so no separate outline is needed for it.
    if view == MetricView.PRECISION:
        ax.add_patch(Circle(pred_center, pred_radius, fill=False, edgecolor=POS_COLOR,
                            linewidth=2.0, linestyle=(0, (5, 3)), zorder=1.5))
    elif view == MetricView.ACCURACY:
        side = CANVAS_BOUNDS[1] - CANVAS_BOUNDS[0]
        ax.add_patch(Rectangle((CANVAS_BOUNDS[0], CANVAS_BOUNDS[0]), side, side,
                               fill=False, edgecolor="#555555", linewidth=2.0,
                               linestyle=(0, (5, 3)), zorder=1.5))

    marker_handles: dict[str, PathCollection] = {}
    for cat, mask, marker, color, label in CATEGORIES:
        if not mask.any():
            continue
        opacity, ring = _hover_overlay(cat, view)
        scatter = ax.scatter(X[mask, 0], X[mask, 1], marker=marker, s=MARKER_SIZE,
                             facecolor=color, edgecolor="white", linewidth=0.8,
                             alpha=opacity, zorder=3, label=label)
        if label is not None:
            marker_handles[label] = scatter
        if ring == "hit":
            _draw_rings(ax, mask, color, dashed=False)
        elif ring == "miss":
            _draw_rings(ax, mask, MISS_COLOR, dashed=True)

    if view == MetricView.PRECISION:
        _label_region(ax, tp, "TP", LABEL_OFFSET_TP)
        _label_region(ax, fp, "FP", LABEL_OFFSET_FP)
    elif view == MetricView.RECALL:
        _label_region(ax, tp, "TP", LABEL_OFFSET_TP)
        _label_region(ax, fn, "FN", LABEL_OFFSET_FN)

    ax.text(CANVAS_BOUNDS[0] + 0.02, CANVAS_BOUNDS[1] - 0.02, VIEW_TITLES[view],
            fontsize=13, fontweight="bold", ha="left", va="top", color="#333333", zorder=5)

    # One legend, one shared box, laid out as a 2-column grid (matplotlib fills
    # row-major): row 1 is "actual" (marker shape — what the points are), row 2
    # is "predicted" (region shading — what the boundary calls); accuracy adds
    # a third row spelling out its halo grammar (hit/miss), since precision/
    # recall already tag TP/FP/FN on the canvas instead.
    legend_handles = [
        marker_handles["actual positive"],
        marker_handles["actual negative"],
        Patch(facecolor=POS_COLOR, edgecolor="none", alpha=0.13, label="predicted positive"),
        Patch(facecolor=NEG_COLOR, edgecolor="none", alpha=0.07, label="predicted negative"),
    ]
    if view == MetricView.ACCURACY:
        legend_handles += _halo_legend_handles(ax)

    # `bbox_to_anchor` needs axes-fraction coordinates (the default `transAxes`)
    # rather than data coordinates: `transData` fights `tight_layout` over the
    # axes box and the legend ends up adrift outside the square. Convert the
    # intended anchor — bottom-center of the square, `LEGEND_MARGIN` above its
    # edge — into a fraction of the current (square, equal-aspect) axes.
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    legend_x_frac = (sum(CANVAS_BOUNDS) / 2 - x0) / (x1 - x0)
    legend_y_frac = (CANVAS_BOUNDS[0] + LEGEND_MARGIN - y0) / (y1 - y0)
    ax.legend(handles=legend_handles, loc="lower center",
              bbox_to_anchor=(legend_x_frac, legend_y_frac), ncol=2,
              fontsize=LEGEND_FONT_SIZE, framealpha=0.9,
              columnspacing=1.2, handletextpad=0.4, borderaxespad=0.3)


def render_view(view: MetricView) -> Figure:
    """Render one metric view as its own standalone figure."""
    fig, ax = _new_axes()
    _draw_view(ax, view)
    fig.tight_layout()
    return fig


def render_precision_recall() -> Figure:
    """Render precision and recall side by side, for direct visual comparison."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    for ax, view in zip(axes, (MetricView.PRECISION, MetricView.RECALL)):
        _setup_axes(ax)
        _draw_view(ax, view)
    fig.tight_layout()
    return fig


print(f"metric views: {[v.value for v in MetricView]}")

# ── Render and save every view ────────────────────────────────────────────────
#%% Render and save every view

def _save(fig: Figure, slug: str) -> None:
    """Save a figure as PNG (always) and SVG (only when SAVE_SVG is on)."""
    fig.savefig(PLOT_DIR / f"{slug}.png", dpi=150)
    if SAVE_SVG:
        fig.savefig(PLOT_DIR / f"{slug}.svg")
    plt.close(fig)
    print(f"saved {slug}.png" + (" / .svg" if SAVE_SVG else ""))


for view in MetricView:
    _save(render_view(view), f"classification_metrics_venn_{view}_{SCENARIO}")

_save(render_precision_recall(), f"classification_metrics_venn_precision_recall_{SCENARIO}")
