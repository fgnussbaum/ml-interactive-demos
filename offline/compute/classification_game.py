"""
FastAPI router for the Model Progression game.

All endpoints are stateless: the client holds the current GameState as JSON
and sends it with every action. The server applies the transition, runs ML
if needed, and returns the new state plus derived display data.

Engine instances are lazily created per scenario and cached for the lifetime
of the process (CV predictions are expensive; the engine reuses them).
"""
from __future__ import annotations

from typing import ClassVar

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from game.datasets import REGISTRY, load_dataset, scenario_overview
from game.engine import Engine, ModelResult
from game.flow import (
    EvalConfig, GameState, Metric, ModelConfig, ModelID,
    GUARDS, MODELS, NODES, TRAPS,
    apply_explore, apply_train, compute_score,
)
from game.quips import pick_quip, quip_flags

# ── Engine pool (one per dataset+scenario, lazy-loaded) ────────────────────────

_engines: dict[str, Engine] = {}


def _engine(dataset: str) -> Engine:
    if dataset not in _engines:
        try:
            _engines[dataset] = Engine(dataset)
        except ValueError as exc:
            raise ValueError(str(exc))
    return _engines[dataset]


# ── Pydantic request / response models ────────────────────────────────────────

class EvalConfigIn(BaseModel):
    cost_fn: float = 10.0
    cost_fp: float = 1.0


class ModelConfigIn(BaseModel):
    model_id:  str   = ""
    threshold: float = 0.5


class GameStateIn(BaseModel):
    # Pydantic v2 reserves the name 'model_config' for ConfigDict, so we
    # name the Python attribute 'model_cfg' and expose it as 'model_config'
    # in JSON via alias.  populate_by_name allows Python code to use model_cfg.
    model_config: ClassVar[ConfigDict] = ConfigDict(populate_by_name=True)

    dataset:     str            = "thyroid"
    node_id:     str            = "start"
    trained:     list[str]      = Field(default_factory=list)
    model_cfg:   ModelConfigIn  = Field(default_factory=ModelConfigIn, alias="model_config")
    eval_config: EvalConfigIn   = Field(default_factory=EvalConfigIn)
    thresholds:  dict[str, float] = Field(default_factory=dict)
    knn_k:       int            = 5


class InitRequest(BaseModel):
    dataset: str   = "thyroid"
    cost_fn: float = 10.0
    cost_fp: float = 1.0


class ActionIn(BaseModel):
    type:     str   # "train" (new or focus-switch) | "explore" (navigate a branch)
    model_id: str = ""   # for type == "train"
    target:   str = ""   # for type == "explore": destination node id


class ActionRequest(BaseModel):
    state:  GameStateIn
    action: ActionIn


class SweepRequest(BaseModel):
    model_id: str
    state:    GameStateIn


class ShipRequest(BaseModel):
    state:     GameStateIn
    traps_hit: int = 0   # client-tracked count of wrong choices made this game


# ── Response models ───────────────────────────────────────────────────────────

class TrapOut(BaseModel):
    id:      str
    message: str


class TrainResultOut(BaseModel):
    model_id:  str
    label:     str
    accuracy:  float
    macro_f1:  float
    real_cost: float
    cm:        list[list[int]]


class ExploreOut(BaseModel):
    target: str
    label:  str


class ActionResponse(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(populate_by_name=True)

    new_state:          GameStateIn | None
    result:             TrainResultOut | None
    available_trains:   list[str]
    trap_trains:        list[str]
    available_explores: list[ExploreOut] = Field(default_factory=list)
    trap:               TrapOut | None
    quip:               str = ""


class SweepRow(BaseModel):
    threshold: float
    cost:      float
    f1:        float
    accuracy:  float
    cm:        list[list[int]]


class SweepResponse(BaseModel):
    rows:   list[SweepRow]
    best_t: float


class KCurveRow(BaseModel):
    k:        int
    cost:     float
    f1:       float
    accuracy: float
    cm:       list[list[int]]


class KCurveResponse(BaseModel):
    rows:   list[KCurveRow]
    best_k: int


class MilestoneOut(BaseModel):
    id:       str
    label:    str
    points:   int
    achieved: bool


class ShipResponse(BaseModel):
    model_id:           str
    model_label:        str
    threshold:          float
    test_cost:          float           # held-out test set, consulted once
    test_accuracy:      float
    test_f1:            float
    cv_cost:            float | None    # in-game 5-fold CV cost for the same model+threshold
    score:              int             # 0-100, completeness minus trap penalty
    milestones:         list[MilestoneOut]
    trap_penalty_total: int
    traps_hit:          int


class ModelInfoOut(BaseModel):
    label:             str
    has_proba:         bool
    tunable_threshold: bool
    tooltip:           str = ""


class NodeInfoOut(BaseModel):
    description: str


class TrapInfoOut(BaseModel):
    message: str


class ConfigResponse(BaseModel):
    models: dict[str, ModelInfoOut]
    nodes:  dict[str, NodeInfoOut]
    traps:  dict[str, TrapInfoOut]


class ClassStatOut(BaseModel):
    name:  str
    count: int
    prop:  float
    role:  str    # "event" | "safe"
    color: str    # hex for sparkbar / distribution plot


class DatasetOut(BaseModel):
    id:                str
    title:             str
    blurb:             str
    intro:             str
    eda_callout:        str
    eda_callout_title:  str
    eda_note:           str
    game_callout:       str
    game_callout_title: str
    game_note:          str
    unit_noun:         str
    citation:          str
    cost_labels:       dict[str, str]
    cost_defaults:     dict[str, float]
    show_cost:         bool
    exclude_models:    list[str]
    node_descriptions: dict[str, str]
    n_samples:         int
    n_features:        int
    classes:           list[ClassStatOut]


# ── Helpers ───────────────────────────────────────────────────────────────────

def _to_python_state(gs: GameStateIn) -> GameState:
    """Convert API GameState to the internal Python GameState.

    All metrics are always enabled in the web game (no metric-toggle UI).
    """
    return GameState(
        node_id=gs.node_id,
        trained=[ModelID(m) for m in gs.trained],
        model_config=ModelConfig(
            model_id=gs.model_cfg.model_id,
            threshold=gs.model_cfg.threshold,
        ),
        eval_config=EvalConfig(
            cost_fn=gs.eval_config.cost_fn,
            cost_fp=gs.eval_config.cost_fp,
            metrics={Metric.ACCURACY, Metric.F1, Metric.COST, Metric.CONFUSION_MATRIX},
        ),
        thresholds={ModelID(k): v for k, v in gs.thresholds.items()},
        knn_k=gs.knn_k,
    )


def _to_api_state(gs: GameState, dataset: str) -> GameStateIn:
    return GameStateIn(
        dataset=dataset,
        node_id=gs.node_id,
        trained=[str(m) for m in gs.trained],
        model_cfg=ModelConfigIn(
            model_id=str(gs.model_config.model_id),
            threshold=gs.model_config.threshold,
        ),
        eval_config=EvalConfigIn(
            cost_fn=gs.eval_config.cost_fn,
            cost_fp=gs.eval_config.cost_fp,
        ),
        thresholds={str(k): v for k, v in gs.thresholds.items()},
        knn_k=gs.knn_k,
    )


def _available_trains(state: GameState,
                      excluded: frozenset[str] = frozenset()) -> list[str]:
    """Model IDs that can be trained right now (guard passes, not yet trained)."""
    node = NODES.get(state.node_id)
    if node is None:
        return []
    result = []
    for t in node.train_transitions:
        if str(t.target_model) in excluded:
            continue
        if t.target_model in state.trained:
            continue
        if t.to == "TRAP":
            continue
        if GUARDS[t.guard](state):
            result.append(str(t.target_model))
    return result


def _trap_trains(state: GameState, excluded: frozenset[str] = frozenset()) -> list[str]:
    """Model IDs offered as deliberate trap choices at the current node.

    These are transitions flagged offer=true in the YAML that would currently
    block — either a hard TRAP or a guard that does not pass. They render as
    normal-looking train buttons; clicking one returns a trap message without
    advancing, so the student learns the principle and may continue.
    """
    node = NODES.get(state.node_id)
    if node is None:
        return []
    result = []
    for t in node.train_transitions:
        if str(t.target_model) in excluded:
            continue
        if not t.offer:
            continue
        if t.target_model in state.trained:
            continue
        if t.to == "TRAP" or not GUARDS[t.guard](state):
            result.append(str(t.target_model))
    return result


def _available_explores(state: GameState) -> list[ExploreOut]:
    """Entry (explore) actions whose guard passes at the current node."""
    node = NODES.get(state.node_id)
    if node is None:
        return []
    return [
        ExploreOut(target=n.target_node, label=n.label)
        for n in node.nav_transitions
        if GUARDS[n.guard](state)
    ]


def _model_result_out(res: ModelResult) -> TrainResultOut:
    return TrainResultOut(
        model_id=str(res.model_id),
        label=MODELS[res.model_id].label,
        accuracy=res.accuracy,
        macro_f1=res.macro_f1,
        real_cost=res.real_cost,
        cm=res.cm.tolist(),
    )


# ── Endpoints ─────────────────────────────────────────────────────────────────

_datasets_cache: list[DatasetOut] | None = None

# Event class always red; safe classes cycle through a distinct palette so
# multi-class datasets get visually separate colors rather than all-blue.
_EVENT_COLOR  = "#e45756"
_SAFE_PALETTE = ["#4a9eff", "#54a24b", "#f4a261"]


def _class_colors(stats: list) -> list[str]:
    safe_i = 0
    out = []
    for c in stats:
        if c.role == "event":
            out.append(_EVENT_COLOR)
        else:
            out.append(_SAFE_PALETTE[safe_i % len(_SAFE_PALETTE)])
            safe_i += 1
    return out


def get_datasets() -> list[DatasetOut]:
    """Return picker metadata for every registered dataset, with derived stats.

    Class distributions and sample/feature counts are computed from the data
    (cached for the process lifetime) so they can never drift from the CSVs.
    """
    global _datasets_cache
    if _datasets_cache is None:
        out: list[DatasetOut] = []
        for ds_id, spec in REGISTRY.items():
            n, n_feat, stats = scenario_overview(ds_id)
            colors = _class_colors(stats)
            out.append(DatasetOut(
                id=ds_id,
                title=spec.title,
                blurb=spec.blurb,
                intro=spec.intro,
                eda_callout=spec.eda_callout,
                eda_callout_title=spec.eda_callout_title,
                eda_note=spec.eda_note,
                game_callout=spec.game_callout,
                game_callout_title=spec.game_callout_title,
                game_note=spec.game_note,
                unit_noun=spec.unit_noun,
                citation=spec.citation,
                cost_labels=spec.cost_labels,
                cost_defaults=spec.cost_defaults,
                show_cost=spec.show_cost,
                exclude_models=spec.exclude_models,
                node_descriptions=spec.node_descriptions,
                n_samples=n,
                n_features=n_feat,
                classes=[
                    ClassStatOut(name=c.name, count=c.count, prop=c.prop,
                                 role=c.role, color=col)
                    for c, col in zip(stats, colors)
                ],
            ))
        _datasets_cache = out
    return _datasets_cache


def get_config() -> ConfigResponse:
    """Return static game graph data: model labels, node descriptions, trap messages."""
    return ConfigResponse(
        models={
            k: ModelInfoOut(
                label=v.label,
                has_proba=v.has_proba,
                tunable_threshold=v.tunable_threshold,
                tooltip=v.tooltip,
            )
            for k, v in MODELS.items()
        },
        nodes={
            k: NodeInfoOut(description=v.description)
            for k, v in NODES.items()
        },
        traps={
            k: TrapInfoOut(message=v.message)
            for k, v in TRAPS.items()
        },
    )


def init_game(req: InitRequest) -> ActionResponse:
    """Create initial game state for the chosen scenario and cost parameters."""
    # Trigger engine load (may take a few seconds on first call).
    _engine(req.dataset)

    excluded = frozenset(REGISTRY[req.dataset].exclude_models)
    state = GameState(
        node_id="start",
        trained=[],
        model_config=ModelConfig(model_id=""),
        eval_config=EvalConfig(
            cost_fn=req.cost_fn,
            cost_fp=req.cost_fp,
            metrics={Metric.ACCURACY, Metric.F1, Metric.COST, Metric.CONFUSION_MATRIX},
        ),
    )
    return ActionResponse(
        new_state=_to_api_state(state, req.dataset),
        result=None,
        available_trains=_available_trains(state, excluded),
        trap_trains=_trap_trains(state, excluded),
        available_explores=_available_explores(state),
        trap=None,
    )


def take_action(req: ActionRequest) -> ActionResponse:
    """Apply a train, focus-switch, or explore action and return the updated state.

    type == "explore": navigate into a branch node (no ML runs).
    type == "train": train (or, if already trained, refocus) a model.
    If blocked by the transition graph, returns a trap message with state unchanged.
    """
    dataset  = req.state.dataset
    state    = _to_python_state(req.state)
    eng      = _engine(dataset)
    excluded = frozenset(REGISTRY[dataset].exclude_models)

    spec      = REGISTRY[dataset]
    show_cost = spec.show_cost

    def _blocked(trap) -> ActionResponse:
        return ActionResponse(
            new_state=req.state,
            result=None,
            available_trains=_available_trains(state, excluded),
            trap_trains=_trap_trains(state, excluded),
            available_explores=_available_explores(state),
            trap=TrapOut(id=trap.id, message=trap.message),
        )

    # ── Explore (entry) action — pure navigation, no training ─────────────────
    if req.action.type == "explore":
        tr = apply_explore(state, req.action.target)
        if tr.trap is not None:
            return _blocked(tr.trap)
        assert tr.new_state is not None
        return ActionResponse(
            new_state=_to_api_state(tr.new_state, dataset),
            result=None,
            available_trains=_available_trains(tr.new_state, excluded),
            trap_trains=_trap_trains(tr.new_state, excluded),
            available_explores=_available_explores(tr.new_state),
            trap=None,
        )

    # ── Train (or focus-switch) action ────────────────────────────────────────
    try:
        model_id = ModelID(req.action.model_id)
    except ValueError:
        raise ValueError(f"Unknown model_id: {req.action.model_id!r}")

    if str(model_id) in excluded:
        raise ValueError(f"Model {req.action.model_id!r} is not available for this dataset.")

    tr = apply_train(state, model_id)
    if tr.trap is not None:
        return _blocked(tr.trap)

    assert tr.new_state is not None
    new_state = tr.new_state

    if model_id in state.trained:
        # Focus switch — fetch from cache, no training; no quip.
        res  = eng.get_result(model_id, new_state.eval_config, knn_k=new_state.knn_k)
        quip = ""
    else:
        # New model — run CV (may be cached from a previous game).
        res = eng.train(model_id, new_state.eval_config, knn_k=new_state.knn_k)

        prev_mid    = state.model_config.model_id
        prev_result: ModelResult | None = (
            eng.get_result(ModelID(prev_mid), state.eval_config, knn_k=state.knn_k)
            if prev_mid and ModelID(prev_mid) in state.trained
            else None
        )
        flags = quip_flags(
            state.trained, model_id,
            show_cost=show_cost,
        )
        quip = pick_quip(
            spec.quips,
            prev_result, res,
            model_label=MODELS[model_id].label,
            **flags,
        )

    return ActionResponse(
        new_state=_to_api_state(new_state, dataset),
        result=_model_result_out(res) if res is not None else None,
        available_trains=_available_trains(new_state, excluded),
        trap_trains=_trap_trains(new_state, excluded),
        available_explores=_available_explores(new_state),
        trap=None,
        quip=quip,
    )


def threshold_sweep(req: SweepRequest) -> SweepResponse:
    """50-point threshold sweep for a has_proba model.

    Returns (threshold, cost, f1, accuracy) rows and the cost-optimal threshold.
    Requires the model to have been trained in this session (CV cache present).
    """
    state = _to_python_state(req.state)
    eng   = _engine(req.state.dataset)

    try:
        model_id = ModelID(req.model_id)
    except ValueError:
        raise ValueError(f"Unknown model_id: {req.model_id!r}")

    rows, best_t = eng.threshold_sweep(model_id, state.eval_config)
    return SweepResponse(
        rows=[SweepRow(threshold=t, cost=c, f1=f, accuracy=a, cm=cm) for t, c, f, a, cm in rows],
        best_t=best_t,
    )


def k_curve(req: SweepRequest) -> KCurveResponse:
    """KNN k validation curve: (k, cost, f1, accuracy) rows and the min-cost k.

    Each k is a distinct scaled-KNN model, trained and cached on demand, so the
    first call sweeps the grid and subsequent k selections are instant.
    """
    state = _to_python_state(req.state)
    eng   = _engine(req.state.dataset)

    rows, best_k = eng.k_sweep(state.eval_config)
    return KCurveResponse(
        rows=[KCurveRow(k=k, cost=c, f1=f, accuracy=a, cm=cm) for k, c, f, a, cm in rows],
        best_k=best_k,
    )


# ── EDA response models ───────────────────────────────────────────────────────

class BoxClassStats(BaseModel):
    name: str
    q1: float
    median: float
    q3: float
    lowerfence: float
    upperfence: float
    mean: float
    points: list[float] = []


class BoxPlot(BaseModel):
    feature: str
    classes: list[BoxClassStats]
    is_binary: bool = False


BoxPlot.model_rebuild()


class BarItem(BaseModel):
    label: str
    value: float


class ScatterSeries(BaseModel):
    name: str
    x:    list[float]
    y:    list[float]


class EdaResponse(BaseModel):
    chart1_title:   str
    chart1_xlabel:  str
    chart1_items:   list[BarItem]
    chart1_colors:  list[str]
    chart1_threshold: float | None = None
    chart1_type:    str = "bar"        # "bar" | "scatter"
    chart1_ylabel:  str | None = None  # y-axis label for scatter
    chart1_scatter: list[ScatterSeries] | None = None  # series for scatter type

    chart2_title: str
    chart2_xlabel: str
    chart2_items: list[BarItem]
    chart2_colors: list[str]
    chart2_refline: float | None = None

    chart3_title: str
    chart3_plots: list[BoxPlot]
    chart3_default: list[str] = []  # feature names shown by default (top-3); rest available on click
    class_colors: dict[str, str]   # class_name -> hex, used for box-plot trace colors

    feature_legend: dict[str, str] | None = None  # abbr -> full name, shown as a panel footnote


EdaResponse.model_rebuild()


# ── EDA computation helpers ───────────────────────────────────────────────────

_STRIP_RNG = np.random.default_rng(42)
_MAX_STRIP  = 200

def _box_stats(values: np.ndarray) -> dict:
    q1, q2, q3 = np.percentile(values, [25, 50, 75])
    iqr = q3 - q1
    lower = float(max(values.min(), q1 - 1.5 * iqr))
    upper = float(min(values.max(), q3 + 1.5 * iqr))
    pts = values if len(values) <= _MAX_STRIP else values[_STRIP_RNG.choice(len(values), _MAX_STRIP, replace=False)]
    return {
        "q1": float(q1), "median": float(q2), "q3": float(q3),
        "lowerfence": lower, "upperfence": upper, "mean": float(values.mean()),
        "points": [round(float(v), 4) for v in pts],
    }


def _compute_wine_eda() -> EdaResponse:
    import pandas as pd
    from pathlib import Path
    repo_root = Path(__file__).parent.parent.parent
    df = pd.read_csv(repo_root / "data" / "WineQT.csv")
    df["label"] = df["quality"].apply(lambda q: "good" if q >= 7 else "not_good")
    feat_cols = [c for c in df.columns if c not in ("quality", "Id", "label")]
    n_total = len(df)
    n_good = int((df["label"] == "good").sum())

    qcounts = df["quality"].value_counts().sort_index()
    chart1_items  = [BarItem(label=str(q), value=float(cnt)) for q, cnt in qcounts.items()]
    chart1_colors = ["#00662c" if q >= 7 else "#aec6e8" for q in qcounts.index]

    corrs = df[feat_cols].corrwith(df["quality"]).abs().sort_values(ascending=False)
    chart2_items  = [BarItem(label=feat, value=float(r)) for feat, r in corrs.items()]
    chart2_colors = ["#00662c"] + ["#aec6e8"] * (len(corrs) - 1)

    default3 = list(corrs.index[:3])
    box_plots = []
    for feat in corrs.index:
        classes = [
            BoxClassStats(name=cls, **_box_stats(df[df["label"] == cls][feat].values))
            for cls in ("good", "not_good")
        ]
        is_binary = int(df[feat].nunique()) <= 2
        box_plots.append(BoxPlot(feature=feat, classes=classes, is_binary=is_binary))

    pct_good = round(n_good / n_total * 100)
    return EdaResponse(
        chart1_title=f"Only {pct_good}% of wines score ≥ 7 - strong class imbalance",
        chart1_xlabel="Wine quality score",
        chart1_items=chart1_items,
        chart1_colors=chart1_colors,
        chart1_threshold=6.5,
        chart2_title="Alcohol content is the strongest single predictor",
        chart2_xlabel="|Pearson r| with quality score",
        chart2_items=chart2_items,
        chart2_colors=chart2_colors,
        chart3_title="Top features separate classes - but with heavy overlap",
        chart3_plots=box_plots,
        chart3_default=default3,
        class_colors={"good": "#00662c", "not_good": "#aec6e8"},
    )


def _compute_thyroid_eda() -> EdaResponse:
    import pandas as pd

    ds = load_dataset("thyroid", seed=42)
    X  = np.vstack([ds.X_train, ds.X_test])
    y  = np.concatenate([ds.y_train, ds.y_test])
    cls_names = ds.class_names   # ["sick", "normal"] after YAML rename

    counts = np.array([(y == i).sum() for i in range(len(cls_names))])
    props  = counts / len(y)
    chart1_items  = [BarItem(label=name, value=float(p)) for name, p in zip(cls_names, props)]
    chart1_colors = ["#e45756" if name != "normal" else "#4a9eff" for name in cls_names]

    # Rank all features by |Pearson r| with the binary target (sick=1, normal=0).
    # For binary features this equals the phi coefficient; for continuous features
    # it is the point-biserial correlation. One formula, no ML model needed.
    positive_idx = ds.class_names.index("sick")
    y_binary = (y == positive_idx).astype(float)
    corrs: dict[str, float] = {}
    for j, name in enumerate(ds.feature_names):
        r = float(np.corrcoef(X[:, j], y_binary)[0, 1])
        corrs[name] = abs(r)

    top_feat = max(corrs, key=corrs.__getitem__)
    top_feat_label = top_feat

    # Sort bars by natural feature name order (V1, V2 … V21) so labels are
    # predictable on screen. The top-corr feature is highlighted green wherever
    # it falls; it is NOT pre-selected — user still clicks to trigger the milestone.
    import re as _re
    def _name_key(name: str) -> tuple:
        m = _re.match(r'^([A-Za-z_]*)(\d+)$', name)
        return (m.group(1), int(m.group(2))) if m else (name, 0)

    name_sorted = sorted(corrs.items(), key=lambda x: _name_key(x[0]))
    chart2_items  = [BarItem(label=feat, value=sc) for feat, sc in name_sorted]
    chart2_colors = ["#00662c" if feat == top_feat else "#aec6e8" for feat, sc in name_sorted]

    ranked = sorted(corrs.items(), key=lambda x: x[1], reverse=True)  # for top3 selection below

    df_feat = pd.DataFrame(X, columns=ds.feature_names)
    df_feat["class"] = [cls_names[int(yi)] for yi in y]

    continuous = {
        name for j, name in enumerate(ds.feature_names)
        if len(np.unique(X[:, j])) > 2
    }
    # Top-3 default view: pick continuous features with a visible median gap.
    cont_ranked = [(feat, sc) for feat, sc in ranked if feat in continuous]
    top3_feats: list[str] = []
    for feat, _ in cont_ranked:
        meds = [float(np.median(df_feat[df_feat["class"] == c][feat].values)) for c in cls_names]
        max_med = max(abs(m) for m in meds) or 1.0
        if abs(meds[0] - meds[1]) / max_med > 0.10:
            top3_feats.append(feat)
        if len(top3_feats) == 3:
            break

    box_plots = []
    for feat, _ in ranked:
        classes = [
            BoxClassStats(name=cls, **_box_stats(df_feat[df_feat["class"] == cls][feat].values))
            for cls in cls_names
        ]
        box_plots.append(BoxPlot(feature=feat, classes=classes, is_binary=feat not in continuous))

    return EdaResponse(
        chart1_title="92% of patients are healthy - accuracy alone is deceiving",
        chart1_xlabel="Proportion of patients",
        chart1_items=chart1_items,
        chart1_colors=chart1_colors,
        chart2_title=f"{top_feat_label} has the strongest correlation with thyroid disease",
        chart2_xlabel="|Pearson r| with target (sick = 1)",
        chart2_items=chart2_items,
        chart2_colors=chart2_colors,
        chart2_refline=None,
        chart3_title="Feature distributions differ between sick and healthy patients",
        chart3_plots=box_plots,
        chart3_default=top3_feats,
        class_colors={"sick": "#e45756", "normal": "#4a9eff"},
    )


_SEEDS_FEAT_LABELS = {
    "A": "Area", "P": "Perimeter", "C": "Compactness",
    "LK": "Kernel length", "WK": "Kernel width",
    "A_Coef": "Asymmetry coeff.", "LKG": "Groove length",
}
_SEEDS_CLASS_COLORS = {"Canadian": "#54a24b", "Kama": "#4a9eff", "Rosa": "#e45756"}


def _compute_seeds_eda() -> EdaResponse:
    from sklearn.tree import DecisionTreeClassifier
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    from sklearn.metrics import f1_score

    ds = load_dataset("seeds", seed=42)
    X  = np.vstack([ds.X_train, ds.X_test])
    y  = np.concatenate([ds.y_train, ds.y_test])
    cls_names = ds.class_names   # alphabetically sorted: ["Canadian", "Kama", "Rosa"]

    # Single-feature separability via CV stump macro-F1 (consistent with thyroid EDA)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    sep_scores: dict[str, float] = {}
    for j, name in enumerate(ds.feature_names):
        y_pred = cross_val_predict(
            DecisionTreeClassifier(max_depth=1, random_state=42),
            X[:, [j]], y, cv=cv,
        )
        sep_scores[name] = float(f1_score(y, y_pred, average="macro", zero_division=0))

    ranked        = sorted(sep_scores.items(), key=lambda x: x[1], reverse=True)
    chart2_items  = [BarItem(label=feat, value=sc) for feat, sc in ranked]
    chart2_colors = ["#00662c"] + ["#aec6e8"] * (len(ranked) - 1)
    best_feat     = ranked[0][0]

    # Chart 1: scatter of the two most separating features
    feat_x, feat_y = ranked[0][0], ranked[1][0]
    feat_x_i = ds.feature_names.index(feat_x)
    feat_y_i = ds.feature_names.index(feat_y)
    chart1_scatter = [
        ScatterSeries(
            name=cls,
            x=[float(v) for v in X[y == i, feat_x_i]],
            y=[float(v) for v in X[y == i, feat_y_i]],
        )
        for i, cls in enumerate(cls_names)
    ]

    import pandas as pd
    df_feat = pd.DataFrame(X, columns=ds.feature_names)
    df_feat["class"] = [cls_names[int(yi)] for yi in y]

    default3    = [feat for feat, _ in ranked[:3]]
    box_plots   = [
        BoxPlot(
            feature=feat,
            classes=[
                BoxClassStats(name=cls, **_box_stats(df_feat[df_feat["class"] == cls][feat].values))
                for cls in cls_names
            ],
            is_binary=int(df_feat[feat].nunique()) <= 2,
        )
        for feat, _ in ranked
    ]

    return EdaResponse(
        chart1_title=f"{_SEEDS_FEAT_LABELS.get(feat_x, feat_x)} vs. {_SEEDS_FEAT_LABELS.get(feat_y, feat_y)} — varieties separate in 2D",
        chart1_xlabel=_SEEDS_FEAT_LABELS.get(feat_x, feat_x),
        chart1_ylabel=_SEEDS_FEAT_LABELS.get(feat_y, feat_y),
        chart1_items=[],   # unused for scatter type
        chart1_colors=[],  # unused for scatter type
        chart1_type="scatter",
        chart1_scatter=chart1_scatter,
        chart2_title=f"{_SEEDS_FEAT_LABELS.get(best_feat, best_feat)} is the strongest single variety separator",
        chart2_xlabel="Best single-split macro F1 (5-fold CV)",
        chart2_items=chart2_items,
        chart2_colors=chart2_colors,
        chart3_title="Varieties overlap in feature space - the last few percent are hard",
        chart3_plots=box_plots,
        chart3_default=default3,
        class_colors=_SEEDS_CLASS_COLORS,
        feature_legend=_SEEDS_FEAT_LABELS,
    )


_eda_cache: dict[str, EdaResponse] = {}

_EDA_COMPUTERS = {
    "seeds":   _compute_seeds_eda,
    "wine":    _compute_wine_eda,
    "thyroid": _compute_thyroid_eda,
}


def get_eda(dataset_id: str) -> EdaResponse:
    """Pre-computed EDA data for the dataset intro panel (cached after first call)."""
    if dataset_id not in _eda_cache:
        compute = _EDA_COMPUTERS.get(dataset_id)
        if compute is None:
            raise ValueError(f"No EDA for dataset {dataset_id!r}")
        _eda_cache[dataset_id] = compute()
    return _eda_cache[dataset_id]


def ship(req: ShipRequest) -> ShipResponse:
    """Evaluate the current model on the held-out test set and return a score."""
    state = _to_python_state(req.state)
    eng   = _engine(req.state.dataset)

    if not state.trained:
        raise ValueError(TRAPS["ship_without_model"].message)

    model_id  = ModelID(state.model_config.model_id) if state.model_config.model_id else state.trained[-1]
    threshold = state.thresholds.get(model_id, 0.5)

    ship_score = eng.ship(model_id, state.eval_config, threshold=threshold, knn_k=state.knn_k)
    cv_result  = eng.result_at_threshold(model_id, state.eval_config, threshold, knn_k=state.knn_k)
    breakdown  = compute_score(state, req.traps_hit)
    return ShipResponse(
        model_id=str(model_id),
        model_label=MODELS[model_id].label,
        threshold=threshold,
        test_cost=ship_score.test_cost,
        test_accuracy=ship_score.test_accuracy,
        test_f1=ship_score.test_f1,
        cv_cost=cv_result.real_cost if cv_result is not None else None,
        score=breakdown.score,
        milestones=[
            MilestoneOut(id=m.id, label=m.label, points=m.points, achieved=m.achieved)
            for m in breakdown.milestones
        ],
        trap_penalty_total=breakdown.trap_penalty_total,
        traps_hit=breakdown.traps_hit,
    )
