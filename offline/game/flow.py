"""
Game flow state machine for the Model Progression demo.

Defines GameState, guard predicates, trap messages, the node catalogue,
and apply_train() — the single transition resolver.
No ML code lives here; the backend imports this module to drive game logic.

Data (models, traps, nodes) is loaded from config.yaml at import time.
Guard callables live in guards.py; model-lookup-dependent guards are
added here after MODELS is built.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Callable

import yaml

from .guards import BASE_GUARDS, Guard


# ── Enums ─────────────────────────────────────────────────────────────────────

class Metric(StrEnum):
    ACCURACY         = "accuracy"
    F1               = "f1"
    CONFUSION_MATRIX = "confusion_matrix"
    COST             = "cost"


class ModelID(StrEnum):
    BASELINE          = "baseline"
    STUMP             = "stump"
    TREE_D4           = "tree_d4"
    RANDOM_FOREST     = "random_forest"
    TREE_BALANCED     = "tree_balanced"
    RF_BALANCED       = "rf_balanced"
    KNN               = "knn"
    LOGREG            = "logreg"
    LOGREG_BALANCED   = "logreg_balanced"
    MLP               = "mlp"


class ActionType(StrEnum):
    TRAIN                = "train"
    EXPLORE              = "explore"
    TOGGLE_METRIC        = "toggle_metric"
    ADJUST_COSTS         = "adjust_costs"
    SHIP                 = "ship"
    VIEW_THRESHOLD_SWEEP = "view_threshold_sweep"
    VIEW_K_CURVE         = "view_k_curve"


# ── Data types ────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class ModelMeta:
    label:             str
    phase:             int
    has_proba:         bool
    tunable_threshold: bool
    tooltip:           str = ""


@dataclass
class ModelConfig:
    """Which model is in focus and what decision threshold is applied."""
    model_id:  str
    threshold: float = 0.5


@dataclass
class EvalConfig:
    """Evaluation parameters — cost sliders and visible metric toggles."""
    cost_fn: float = 10.0
    cost_fp: float = 1.0
    metrics: set[Metric] = field(default_factory=lambda: {Metric.ACCURACY})


@dataclass
class GameState:
    node_id:      str
    trained:      list[ModelID]
    model_config: ModelConfig
    eval_config:  EvalConfig
    shipped_with: ModelID | None = None
    thresholds:   dict[ModelID, float] = field(default_factory=dict)
    # KNN's operating number of neighbours, chosen from the k validation curve.
    # The single distance-based model's analogue of a tuned threshold.
    knn_k:        int = 5


def initial_state() -> GameState:
    """Return the canonical starting state."""
    return GameState(
        node_id="start",
        trained=[],
        model_config=ModelConfig(model_id=""),
        eval_config=EvalConfig(),
    )


# ── Node and transition types ─────────────────────────────────────────────────

@dataclass(frozen=True)
class Trap:
    id:      str
    message: str


@dataclass(frozen=True)
class TrainTransition:
    """One row in a node's train-action routing table.

    to == "TRAP"              → always blocked, show TRAPS[trap_id]
    guard fails               → blocked,         show TRAPS[trap_id]
    guard passes, to != "TRAP"→ advance to node `to`

    trap_id required whenever blocking is possible (to=="TRAP" or guard!="always").

    offer marks a blocking transition that should still be presented as a
    clickable option in the web UI (a deliberate "trap" choice). The console
    game ignores it — it lists every transition regardless.
    """
    target_model: ModelID
    guard:        str
    to:           str
    trap_id:      str | None
    offer:        bool = False


@dataclass(frozen=True)
class NavTransition:
    """A non-training "entry" action: move to another node without training.

    Used for the post-Random-Forest exploration branches (e.g. "Explore other
    model types"). The trained log is untouched; only node_id changes.

    guard fails → blocked, show TRAPS[trap_id]; otherwise navigate to target_node.
    offer marks a blocking nav action that should still render as a clickable
    option in the web UI (mirrors TrainTransition.offer).
    """
    target_node: str
    label:       str
    guard:       str
    trap_id:     str | None
    offer:       bool = False


@dataclass(frozen=True)
class GlobalAction:
    action:   ActionType
    guard:    str
    trap_id:  str | None


@dataclass
class GameNode:
    id:                str
    description:       str
    model:             ModelID | None
    train_transitions: list[TrainTransition]
    nav_transitions:   list[NavTransition]


@dataclass
class TrainResult:
    new_state: GameState | None
    trap:      Trap | None


# ── YAML loading ──────────────────────────────────────────────────────────────

_CONFIG = Path(__file__).parent / "config.yaml"


def _load_config() -> dict:
    with open(_CONFIG, encoding="utf-8") as f:
        return yaml.safe_load(f)


_cfg = _load_config()

MODELS: dict[ModelID, ModelMeta] = {
    ModelID(k): ModelMeta(
        label=v["label"],
        phase=v["phase"],
        has_proba=v["has_proba"],
        tunable_threshold=v.get("tunable_threshold", v["has_proba"]),
        tooltip=v.get("tooltip", ""),
    )
    for k, v in _cfg["models"].items()
}

TRAPS: dict[str, Trap] = {
    k: Trap(id=k, message=v["message"])
    for k, v in _cfg["traps"].items()
}


# ── Guards ────────────────────────────────────────────────────────────────────

GUARDS: dict[str, Guard] = {
    **BASE_GUARDS,
    # These two need MODELS, so they're wired here after MODELS is built.
    "current_has_proba": lambda s: (
        bool(s.model_config.model_id)
        and MODELS[ModelID(s.model_config.model_id)].has_proba
    ),
    "can_sweep": lambda s: (
        bool(s.model_config.model_id)
        and MODELS[ModelID(s.model_config.model_id)].has_proba
        and Metric.COST in s.eval_config.metrics
    ),
}


# ── Scoring ─────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class Milestone:
    id:     str
    label:  str
    guard:  str
    points: int


@dataclass(frozen=True)
class Scoring:
    milestones:   list[Milestone]
    trap_penalty: int
    clamp_min:    int
    clamp_max:    int


def _build_scoring(cfg: dict) -> Scoring:
    sc = cfg["scoring"]
    return Scoring(
        milestones=[
            Milestone(id=m["id"], label=m["label"], guard=m["guard"], points=m["points"])
            for m in sc["milestones"]
        ],
        trap_penalty=sc["trap_penalty"],
        clamp_min=sc["clamp_min"],
        clamp_max=sc["clamp_max"],
    )


SCORING: Scoring = _build_scoring(_cfg)


@dataclass(frozen=True)
class MilestoneStatus:
    id:       str
    label:    str
    points:   int
    achieved: bool


@dataclass(frozen=True)
class ScoreBreakdown:
    score:              int
    milestones:         list[MilestoneStatus]
    achieved_points:    int
    trap_penalty_total: int
    traps_hit:          int


def compute_score(state: GameState, traps_hit: int) -> ScoreBreakdown:
    """Compute the ship score from YAML-defined milestones and the trap penalty.

    All three milestones are universal — no per-dataset exclusions needed.
    Trap penalty is subtracted from achieved points; result is clamped.
    """
    statuses: list[MilestoneStatus] = []
    achieved_points = 0
    for m in SCORING.milestones:
        achieved = GUARDS[m.guard](state)
        statuses.append(MilestoneStatus(id=m.id, label=m.label, points=m.points, achieved=achieved))
        if achieved:
            achieved_points += m.points
    penalty = SCORING.trap_penalty * max(0, traps_hit)
    score   = max(SCORING.clamp_min, min(SCORING.clamp_max, achieved_points - penalty))
    return ScoreBreakdown(
        score=score,
        milestones=statuses,
        achieved_points=achieved_points,
        trap_penalty_total=penalty,
        traps_hit=traps_hit,
    )


# ── Node catalogue ────────────────────────────────────────────────────────────

def _build_nodes(cfg: dict) -> dict[str, GameNode]:
    nodes: dict[str, GameNode] = {}
    for node_id, node_cfg in cfg["nodes"].items():
        model_str = node_cfg.get("model")
        transitions = [
            TrainTransition(
                target_model=ModelID(t["target"]),
                guard=t.get("guard", "always"),
                to=t["to"],
                trap_id=t.get("trap"),
                offer=t.get("offer", False),
            )
            for t in node_cfg["train_transitions"]
        ]
        nav_transitions = [
            NavTransition(
                target_node=n["target"],
                label=n["label"],
                guard=n.get("guard", "always"),
                trap_id=n.get("trap"),
                offer=n.get("offer", False),
            )
            for n in node_cfg.get("explore_transitions", [])
        ]
        nodes[node_id] = GameNode(
            id=node_id,
            description=node_cfg["description"],
            model=ModelID(model_str) if model_str else None,
            train_transitions=transitions,
            nav_transitions=nav_transitions,
        )
    return nodes


NODES: dict[str, GameNode] = _build_nodes(_cfg)


# ── Global actions ────────────────────────────────────────────────────────────

GLOBAL_ACTIONS: list[GlobalAction] = [
    GlobalAction(ActionType.TOGGLE_METRIC,        guard="always",         trap_id=None),
    GlobalAction(ActionType.ADJUST_COSTS,         guard="always",         trap_id=None),
    GlobalAction(ActionType.SHIP,                 guard="has_any_trained", trap_id="ship_without_model"),
    GlobalAction(ActionType.VIEW_THRESHOLD_SWEEP, guard="can_sweep",       trap_id="no_sweep"),
]


# ── Transition resolver ───────────────────────────────────────────────────────

def apply_train(state: GameState, model_id: ModelID) -> TrainResult:
    """Resolve a train action against the current node's transition table.

    Returns a new GameState on success, or a Trap when blocked.
    Does not run ML — the caller fits the model after a successful result.
    Calling with an already-trained model_id refocuses without re-training.
    """
    if model_id in state.trained:
        return TrainResult(
            new_state=GameState(
                node_id=state.node_id,
                trained=state.trained,
                model_config=ModelConfig(
                    model_id=str(model_id),
                    threshold=state.thresholds.get(model_id, 0.5),
                ),
                eval_config=state.eval_config,
                shipped_with=state.shipped_with,
                thresholds=state.thresholds,
                knn_k=state.knn_k,
            ),
            trap=None,
        )

    node = NODES.get(state.node_id)
    if node is None:
        raise ValueError(f"Unknown node_id: {state.node_id!r}")

    match = next((t for t in node.train_transitions if t.target_model == model_id), None)
    if match is None:
        return TrainResult(new_state=None, trap=TRAPS["skip_complexity"])

    if match.to == "TRAP":
        return TrainResult(new_state=None, trap=TRAPS[match.trap_id])  # type: ignore[arg-type]

    if not GUARDS[match.guard](state):
        trap_id = match.trap_id or "skip_complexity"
        return TrainResult(new_state=None, trap=TRAPS[trap_id])

    return TrainResult(
        new_state=GameState(
            node_id=match.to,
            trained=[*state.trained, model_id],
            model_config=ModelConfig(model_id=str(model_id), threshold=0.5),
            eval_config=state.eval_config,
            shipped_with=state.shipped_with,
            thresholds=state.thresholds,
            knn_k=state.knn_k,
        ),
        trap=None,
    )


def apply_explore(state: GameState, target_node: str) -> TrainResult:
    """Resolve an explore (entry) action against the current node's nav table.

    Navigation never trains: on success the trained log, focus, thresholds and
    knn_k are all preserved and only node_id changes. Returns a Trap when the
    matching nav transition's guard fails (or no such transition exists).
    """
    node = NODES.get(state.node_id)
    if node is None:
        raise ValueError(f"Unknown node_id: {state.node_id!r}")

    match = next((n for n in node.nav_transitions if n.target_node == target_node), None)
    if match is None:
        return TrainResult(new_state=None, trap=TRAPS["skip_complexity"])

    if not GUARDS[match.guard](state):
        trap_id = match.trap_id or "skip_complexity"
        return TrainResult(new_state=None, trap=TRAPS[trap_id])

    return TrainResult(
        new_state=GameState(
            node_id=target_node,
            trained=state.trained,
            model_config=state.model_config,
            eval_config=state.eval_config,
            shipped_with=state.shipped_with,
            thresholds=state.thresholds,
            knn_k=state.knn_k,
        ),
        trap=None,
    )
