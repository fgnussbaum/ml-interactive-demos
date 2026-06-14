"""
Sidecar visualiser for the model-progression game graph.

Renders one panel per game node, listing that node's train options on two
independent channels:

  Left swatch — how ``apply_train`` *resolves* the transition (its type):
      green  — unconditional advance (guard ``always`` → a real node)
      amber  — conditional: valid when the guard passes, else its trap fires
      red    — hard trap (``to: TRAP``), always blocked

  Right badge — what the **web UI actually shows** the player at this node, and
  whether the row is dimmed (hidden):
      shown        — rendered as a live, enabled train button
      shown·bait   — rendered as a normal-looking button that springs a trap
      hidden       — not rendered at all (row greyed out)

"Shown" is state-dependent, so it is evaluated at each node's canonical arrival
state (the models trained on the happy path up to that node). The shown/hidden
rule mirrors ``_available_trains`` / ``_trap_trains`` in
``backend/demos/classification_game.py`` — keep the two in sync.

Explore (nav) transitions are shown below a separator in each panel; they are
always available once a node is reached so they carry no visibility badge.

Run from the repo root:
    .venv/Scripts/python -m game.visualize_graph
    .venv/Scripts/python -m game.visualize_graph --out game/graph.png
"""
from __future__ import annotations

import argparse
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless render to file
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle

from .flow import (
    GUARDS, MODELS, NODES,
    EvalConfig, GameNode, GameState, ModelConfig, ModelID, TrainTransition,
)

# ── Colour scheme ───────────────────────────────────────────────────────────

_VALID  = ("#2e7d32", "#e8f5e9")   # (accent, fill) — transition type
_COND   = ("#ef6c00", "#fff3e0")
_TRAP   = ("#c62828", "#ffebee")

_SHOWN  = ("#1565c0", "#e3f2fd")   # visibility badges
_BAIT   = ("#6a1b9a", "#f3e5f5")
_HIDDEN = ("#9e9e9e", "#f0f0f0")
_NAV    = ("#00695c", "#e0f2f1")   # explore / navigate rows

_HEADER = "#263238"

# ── Layout constants (data units; y grows upward) ───────────────────────────

_WIDTH      = 11.0
_ROW_H      = 0.9
_HEADER_H   = 1.7
_PANEL_GAP  = 0.5
_PAD        = 0.18
_NAV_SEP    = 0.35   # height of separator strip before explore rows

# Canonical happy-path trained set on arrival at each node — drives the
# state-dependent "shown to user" evaluation.
_CANON_TRAINED: dict[str, list[str]] = {
    "start":                 [],
    "baseline_trained":      ["baseline"],
    "stump_trained":         ["baseline", "stump"],
    "tree_d4_trained":       ["baseline", "stump", "tree_d4"],
    "rf_trained":            ["baseline", "stump", "tree_d4", "random_forest"],
    "branch_advanced_trees": ["baseline", "stump", "tree_d4", "random_forest"],
    "branch_other_models":   ["baseline", "stump", "tree_d4", "random_forest"],
}


def _classify(t: TrainTransition) -> tuple[tuple[str, str], str]:
    """Categorise a transition by type and build its outcome label.

    Args:
        t: The transition to classify.

    Returns:
        A ``(colour_pair, outcome_text)`` tuple, where ``colour_pair`` is one of
        the module ``_VALID`` / ``_COND`` / ``_TRAP`` constants.
    """
    if t.to == "TRAP":
        return _TRAP, f"⚠  trap: {t.trap_id}"
    if t.guard == "always":
        return _VALID, f"→  {t.to}"
    return _COND, f"→  {t.to}   (if {t.guard}, else ⚠ {t.trap_id})"


def _canonical_state(node_id: str) -> GameState:
    """Build the canonical arrival GameState for a node.

    Args:
        node_id: Node whose typical state to construct.

    Returns:
        A minimal GameState with the happy-path trained set for ``node_id``.
    """
    return GameState(
        node_id=node_id,
        trained=[ModelID(m) for m in _CANON_TRAINED.get(node_id, [])],
        model_config=ModelConfig(model_id=""),
        eval_config=EvalConfig(),
    )


def _shown_status(node: GameNode, state: GameState) -> dict[str, str]:
    """Resolve each transition to what the web UI shows: enabled / bait / hidden.

    Mirrors ``_available_trains`` and ``_trap_trains`` in
    ``backend/demos/classification_game.py``.

    Args:
        node: The node whose transitions to evaluate.
        state: The game state to evaluate guards against.

    Returns:
        Mapping of target-model id → one of ``"enabled"`` / ``"bait"`` / ``"hidden"``.
    """
    status: dict[str, str] = {}
    for t in node.train_transitions:
        tid = str(t.target_model)
        guard_ok = GUARDS[t.guard](state)
        if t.to != "TRAP" and guard_ok:
            status[tid] = "enabled"                       # available_trains
        elif t.offer and (t.to == "TRAP" or not guard_ok):
            status[tid] = "bait"                          # trap_trains
        else:
            status[tid] = "hidden"
    return status


_BADGE = {
    "enabled": (_SHOWN,  "shown"),
    "bait":    (_BAIT,   "shown · bait"),
    "hidden":  (_HIDDEN, "hidden"),
}


def _draw_node(ax: plt.Axes, node: GameNode, y_top: float) -> float:
    """Draw one node panel: header, colour-coded train rows, and explore rows.

    Args:
        ax: Target axes.
        node: The game node to render.
        y_top: Top edge (data y) where this panel begins.

    Returns:
        The y coordinate of the panel's bottom edge.
    """
    shown  = _shown_status(node, _canonical_state(node.id))
    n_shown = sum(1 for v in shown.values() if v != "hidden")
    n_train = len(node.train_transitions)
    n_nav   = len(node.nav_transitions)
    nav_sep  = _NAV_SEP if n_nav else 0.0
    panel_h  = _HEADER_H + n_train * _ROW_H + nav_sep + n_nav * _ROW_H
    y_bottom = y_top - panel_h

    # ── Header ──
    ax.add_patch(Rectangle((0, y_top - _HEADER_H), _WIDTH, _HEADER_H,
                           facecolor=_HEADER, edgecolor="none"))
    title = node.id
    if node.model is not None:
        title += f"   [{MODELS[node.model].label}]"
    ax.text(_PAD, y_top - 0.42, title, color="white", fontsize=11,
            fontweight="bold", va="center")
    trained = _CANON_TRAINED.get(node.id, [])
    sub = (
        f"{n_shown}/{n_train} train shown   ·   {n_nav} explore"
        f"   ·   on arrival: {trained or '—'}"
    )
    ax.text(_PAD, y_top - 1.0, sub, color="#90a4ae", fontsize=7.5, va="center")
    desc = textwrap.shorten(node.description, width=110, placeholder=" …")
    ax.text(_PAD, y_top - 1.45, desc, color="#cfd8dc", fontsize=7.5, va="center")

    # ── Train option rows ──
    for i, t in enumerate(node.train_transitions):
        (accent, fill), outcome = _classify(t)
        vis = shown[str(t.target_model)]
        hidden = vis == "hidden"
        y_row = y_top - _HEADER_H - i * _ROW_H
        cy = y_row - _ROW_H / 2

        row_fill = _HIDDEN[1] if hidden else fill
        ax.add_patch(Rectangle((0, y_row - _ROW_H), _WIDTH, _ROW_H,
                               facecolor=row_fill, edgecolor="white", linewidth=1))
        # type swatch (greyed when hidden so the visibility channel dominates)
        ax.add_patch(Rectangle((_PAD, y_row - _ROW_H + 0.18), 0.22, _ROW_H - 0.36,
                               facecolor=_HIDDEN[0] if hidden else accent, edgecolor="none"))

        txt_main = "#9e9e9e" if hidden else "#212121"
        txt_out  = "#9e9e9e" if hidden else accent
        ax.text(0.6, cy, MODELS[t.target_model].label, fontsize=9,
                fontweight="bold", color=txt_main, va="center",
                style="italic" if hidden else "normal")
        ax.text(3.9, cy, outcome, fontsize=8, color=txt_out, va="center")

        # visibility badge (pill) on the right
        (b_accent, b_fill), b_label = _BADGE[vis]
        ax.add_patch(FancyBboxPatch((_WIDTH - 2.05, cy - 0.22), 1.85, 0.44,
                                    boxstyle="round,pad=0.02,rounding_size=0.12",
                                    facecolor=b_fill, edgecolor=b_accent, linewidth=1.1))
        ax.text(_WIDTH - 1.12, cy, b_label, fontsize=7.8, color=b_accent,
                ha="center", va="center", fontweight="bold")

    # ── Explore (nav) rows ──
    if n_nav:
        y_nav_top = y_top - _HEADER_H - n_train * _ROW_H
        ax.add_patch(Rectangle((0, y_nav_top - nav_sep), _WIDTH, nav_sep,
                               facecolor="#eceff1", edgecolor="none"))
        ax.text(_PAD, y_nav_top - nav_sep / 2, "↳ explore",
                fontsize=7, color="#546e7a", va="center", style="italic")
        accent_nav, fill_nav = _NAV
        for i, nav in enumerate(node.nav_transitions):
            y_row = y_nav_top - nav_sep - i * _ROW_H
            cy    = y_row - _ROW_H / 2
            ax.add_patch(Rectangle((0, y_row - _ROW_H), _WIDTH, _ROW_H,
                                   facecolor=fill_nav, edgecolor="white", linewidth=1))
            ax.add_patch(Rectangle((_PAD, y_row - _ROW_H + 0.18), 0.22, _ROW_H - 0.36,
                                   facecolor=accent_nav, edgecolor="none"))
            ax.text(0.6, cy, nav.label, fontsize=9, color="#212121", va="center")
            ax.text(3.9, cy, f"→  {nav.target_node}", fontsize=8,
                    color=accent_nav, va="center")

    ax.add_patch(Rectangle((0, y_bottom), _WIDTH, panel_h,
                           facecolor="none", edgecolor="#b0bec5", linewidth=1.2))
    return y_bottom


def _legend(ax: plt.Axes, y: float) -> None:
    """Draw the two-channel legend (transition type + visibility + explore).

    Args:
        ax: Target axes.
        y: Baseline y for the legend strip.
    """
    ax.text(_PAD, y + 0.5, "type:", fontsize=8.5, fontweight="bold", va="center")
    lx = 1.2
    for label, (accent, _) in [("valid", _VALID), ("conditional", _COND), ("trap", _TRAP)]:
        ax.add_patch(Rectangle((lx, y + 0.32), 0.3, 0.36, facecolor=accent, edgecolor="none"))
        ax.text(lx + 0.42, y + 0.5, label, fontsize=8, va="center")
        lx += 2.0

    ax.text(_PAD, y - 0.2, "shown:", fontsize=8.5, fontweight="bold", va="center")
    lx = 1.2
    for vis in ("enabled", "bait", "hidden"):
        (accent, b_fill), label = _BADGE[vis]
        ax.add_patch(FancyBboxPatch((lx, y - 0.42), 0.3, 0.36,
                                    boxstyle="round,pad=0.01,rounding_size=0.1",
                                    facecolor=b_fill, edgecolor=accent, linewidth=1.0))
        ax.text(lx + 0.42, y - 0.24, f"shown · {vis}" if vis != "hidden" else "hidden",
                fontsize=8, va="center")
        lx += 2.6

    ax.text(_PAD, y - 0.9, "explore:", fontsize=8.5, fontweight="bold", va="center")
    lx = 1.2
    accent_nav, _ = _NAV
    ax.add_patch(Rectangle((lx, y - 1.08), 0.3, 0.36, facecolor=accent_nav, edgecolor="none"))
    ax.text(lx + 0.42, y - 0.9, "navigate to another branch", fontsize=8, va="center")


def render(out_path: Path) -> None:
    """Render every node panel into a single figure and save it.

    Args:
        out_path: Destination PNG path.
    """
    nodes = list(NODES.values())
    legend_h = 2.8
    total_h = sum(
        _HEADER_H + len(n.train_transitions) * _ROW_H
        + (_NAV_SEP + len(n.nav_transitions) * _ROW_H if n.nav_transitions else 0.0)
        for n in nodes
    )
    total_h += _PANEL_GAP * (len(nodes) - 1) + legend_h

    fig, ax = plt.subplots(figsize=(12, max(6.0, total_h * 0.42)))
    ax.set_xlim(0, _WIDTH)
    ax.set_ylim(0, total_h)
    ax.axis("off")

    _legend(ax, total_h - 1.1)
    ax.text(_WIDTH - _PAD, total_h - 0.6, "model-progression graph",
            fontsize=9, color="#607d8b", ha="right", va="center", style="italic")

    y = total_h - legend_h
    for node in nodes:
        y = _draw_node(ax, node, y) - _PANEL_GAP

    fig.tight_layout()
    fig.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out_path}")


def main() -> None:
    """Parse arguments and render the graph."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path(__file__).parent / "graph.png",
                        help="output PNG path (default: game/graph.png)")
    args = parser.parse_args()
    render(args.out)


if __name__ == "__main__":
    main()
