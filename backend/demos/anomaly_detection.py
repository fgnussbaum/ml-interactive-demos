from __future__ import annotations

from typing import Literal

import numpy as np
from fastapi import APIRouter
from pydantic import BaseModel
from sklearn.ensemble import IsolationForest

router = APIRouter()


# ---------------------------------------------------------------------------
# Shared helper
# ---------------------------------------------------------------------------

def _fit_scenario(
    train: np.ndarray,
    test_x: np.ndarray,
    test_labels: np.ndarray,
) -> dict:
    stats = {"mean": float(train.mean()), "std": float(train.std())}
    if_model = IsolationForest(n_estimators=100, contamination=0.05, random_state=42)
    if_model.fit(train.reshape(-1, 1))
    # score_samples returns the original paper's score negated; re-negate → (0,1), higher = more anomalous, no contamination offset
    if_train_scores = -if_model.score_samples(train.reshape(-1, 1))
    if_test_scores = -if_model.score_samples(test_x.reshape(-1, 1))
    if_threshold = float(np.percentile(if_train_scores, 95))
    return dict(
        train_values=train.tolist(),
        train_stats=stats,
        if_train_scores=if_train_scores.tolist(),
        if_threshold=if_threshold,
        test_values=test_x.tolist(),
        test_labels=test_labels.tolist(),
        if_test_scores=if_test_scores.tolist(),
    )


# ---------------------------------------------------------------------------
# Unimodal scenario — N(0.30, 0.05²), realistic single-mode server latency
# Both z-score and IF catch the same extreme spikes.
# ---------------------------------------------------------------------------

def _build_unimodal() -> dict:
    rng = np.random.default_rng(42)
    train = rng.normal(0.30, 0.05, 400)

    test_x = rng.normal(0.30, 0.05, 100)
    test_labels = np.zeros(100, dtype=int)

    # All anomalies are extreme spikes — caught by both z-score and IF
    for idx, val in [(15, 0.72), (16, 0.74), (17, 0.72), (35, 0.68), (36, 0.70)]:
        test_x[idx] = val
        test_labels[idx] = 1

    return _fit_scenario(train, test_x, test_labels)


# ---------------------------------------------------------------------------
# Bimodal scenario — two operating modes (low-load / high-load).
# Dead zone between modes defeats z-score; IF catches it.
# ---------------------------------------------------------------------------

def _build_bimodal() -> dict:
    rng = np.random.default_rng(43)
    n_low, n_high = 200, 200
    low_vals = rng.normal(0.22, 0.04, n_low)
    high_vals = rng.normal(0.62, 0.04, n_high)

    train = np.empty(400)
    low_pos = rng.choice(400, n_low, replace=False)
    train[low_pos] = low_vals
    high_mask = np.ones(400, dtype=bool)
    high_mask[low_pos] = False
    train[high_mask] = high_vals
    train = np.clip(train, 0.0, 0.85)

    # Normal test points from the same bimodal mixture
    normal_slots = [i for i in range(100) if i not in (15, 16, 17, 35, 36)]
    t_low = rng.normal(0.22, 0.04, 48)
    t_high = rng.normal(0.62, 0.04, 47)
    normals = np.clip(np.concatenate([t_low, t_high]), 0.0, 0.85)
    rng.shuffle(normals)

    test_x = np.empty(100)
    test_labels = np.zeros(100, dtype=int)
    test_x[normal_slots] = normals[: len(normal_slots)]

    # Burst A — extreme (both z-score and IF catch); >2.7σ above bimodal mean
    for idx, val in [(15, 0.97), (16, 0.98), (17, 0.97)]:
        test_x[idx] = val
        test_labels[idx] = 1

    # Burst B — dead zone between modes (IF catches; z-score misses)
    for idx, val in [(35, 0.40), (36, 0.41)]:
        test_x[idx] = val
        test_labels[idx] = 1

    return _fit_scenario(train, test_x, test_labels)



# ---------------------------------------------------------------------------
# Drifting scenario — training is stable; test mean drifts 0.30 → 0.52.
# Both detectors are frozen at training time, creating many false alarms.
# ---------------------------------------------------------------------------

def _build_drifting() -> dict:
    rng = np.random.default_rng(44)
    train = np.clip(rng.normal(0.30, 0.05, 400), 0.0, 1.0)

    drift = np.linspace(0.0, 0.22, 100)
    test_x = rng.normal(0.0, 0.05, 100) + 0.30 + drift
    test_labels = np.zeros(100, dtype=int)

    # True anomalies: extreme spikes well above even the drifted distribution
    for idx, val in [(48, 0.93), (52, 0.95), (70, 0.92), (80, 0.94), (88, 0.93)]:
        test_x[idx] = val
        test_labels[idx] = 1

    test_x = np.clip(test_x, 0.0, 1.0)
    return _fit_scenario(train, test_x, test_labels)


# ---------------------------------------------------------------------------
# Contaminated scenario — 10% of training labels are wrong (anomalies
# mislabelled as normal). This inflates z-score mean/std, moving the
# detection boundary so moderate test anomalies are missed.
# ---------------------------------------------------------------------------

def _build_contaminated() -> dict:
    rng = np.random.default_rng(45)
    normal_pts = rng.normal(0.30, 0.05, 360)
    contam_pts = rng.normal(0.70, 0.04, 40)
    train = np.clip(rng.permutation(np.concatenate([normal_pts, contam_pts])), 0.0, 1.0)

    test_x = np.clip(rng.normal(0.30, 0.05, 100), 0.0, 1.0)
    test_labels = np.zeros(100, dtype=int)

    # Moderate anomalies — caught by a clean model, hidden by contaminated statistics
    for idx, val in [(15, 0.54), (25, 0.56), (50, 0.55), (65, 0.57), (80, 0.53)]:
        test_x[idx] = val
        test_labels[idx] = 1

    return _fit_scenario(train, test_x, test_labels)


_SCENARIOS: dict[str, dict] = {
    "unimodal":    _build_unimodal(),
    "bimodal":     _build_bimodal(),
    "drifting":    _build_drifting(),
    "contaminated": _build_contaminated(),
}


# ---------------------------------------------------------------------------
# API models
# ---------------------------------------------------------------------------

class InitRequest(BaseModel):
    scenario: Literal["unimodal", "bimodal", "drifting", "contaminated"] = "unimodal"


class TrainStats(BaseModel):
    mean: float
    std: float


class InitResponse(BaseModel):
    train_values: list[float]
    train_stats: TrainStats
    if_train_scores: list[float]
    if_threshold: float
    test_values: list[float]
    test_labels: list[int]
    if_test_scores: list[float]


# ---------------------------------------------------------------------------
# Endpoint
# ---------------------------------------------------------------------------

@router.post("/init", response_model=InitResponse)
def init(req: InitRequest) -> InitResponse:
    d = _SCENARIOS[req.scenario]
    return InitResponse(
        train_values=d["train_values"],
        train_stats=TrainStats(**d["train_stats"]),
        if_train_scores=d["if_train_scores"],
        if_threshold=d["if_threshold"],
        test_values=d["test_values"],
        test_labels=d["test_labels"],
        if_test_scores=d["if_test_scores"],
    )
