from __future__ import annotations

from typing import Literal

import numpy as np
from fastapi import APIRouter
from pydantic import BaseModel
from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs, make_moons
from sklearn.metrics import silhouette_score

router = APIRouter()


# ── Datasets (generated once at import time) ───────────────────────────────

def _scale(X: np.ndarray) -> np.ndarray:
    lo, hi = X.min(axis=0), X.max(axis=0)
    span = np.where(hi - lo > 0, hi - lo, 1.0)
    return (X - (lo + hi) / 2) / span * 6.0


_DATASETS: dict[str, np.ndarray] = {
    "blobs":       _scale(make_blobs(n_samples=150, centers=3, cluster_std=0.8, random_state=42)[0]),
    "overlapping": _scale(make_blobs(n_samples=150, centers=3, cluster_std=1.8, random_state=7)[0]),
    "rings":       _scale(make_moons(n_samples=150, noise=0.1, random_state=42)[0]),
    "many_blobs":  _scale(make_blobs(n_samples=250, centers=5, cluster_std=0.7, random_state=42)[0]),
    "unequal":     _scale(make_blobs(n_samples=[150, 25, 25, 25], cluster_std=0.8, random_state=42)[0]),
}

_ELBOW: dict[str, list[float]] = {
    name: [
        float(KMeans(n_clusters=k, n_init=5, random_state=42).fit(X).inertia_)
        for k in range(1, 9)
    ]
    for name, X in _DATASETS.items()
}


def _sil_score(X: np.ndarray, k: int) -> float | None:
    if k < 2:
        return None
    km = KMeans(n_clusters=k, n_init=5, random_state=42).fit(X)
    return float(silhouette_score(X, km.labels_)) if len(np.unique(km.labels_)) >= 2 else None


_SILHOUETTE: dict[str, list[float | None]] = {
    name: [_sil_score(X, k) for k in range(1, 9)]
    for name, X in _DATASETS.items()
}


def _best_k_elbow(inertias: list[float]) -> int:
    x = np.arange(1, len(inertias) + 1, dtype=float)
    y = np.array(inertias, dtype=float)
    x_n = (x - x[0]) / (x[-1] - x[0])
    y_n = (y - y[0]) / (y[-1] - y[0])
    dx, dy = x_n[-1] - x_n[0], y_n[-1] - y_n[0]
    norm = np.hypot(dx, dy)
    distances = np.abs(dy * x_n - dx * y_n + x_n[-1] * y_n[0] - y_n[-1] * x_n[0]) / norm
    return int(x[int(np.argmax(distances))])


def _best_k_silhouette(silhouettes: list[float | None]) -> int:
    pairs = [(k, s) for k, s in enumerate(silhouettes, start=1) if s is not None]
    return max(pairs, key=lambda p: p[1])[0]


_BEST_K: dict[str, dict[str, int]] = {
    name: {
        "elbow": _best_k_elbow(_ELBOW[name]),
        "silhouette": _best_k_silhouette(_SILHOUETTE[name]),
    }
    for name in _DATASETS
}


# ── Pydantic models ────────────────────────────────────────────────────────

class InitRequest(BaseModel):
    dataset: str = "blobs"


class InitResponse(BaseModel):
    points: list[list[float]]
    elbow_inertia: list[float]
    silhouette_scores: list[float | None]
    best_k_elbow: int
    best_k_silhouette: int


class HalfStep(BaseModel):
    phase: Literal["init", "assign", "update"]
    iteration: int
    centroids: list[list[float]]
    assignments: list[int]
    converged: bool


class RunRequest(BaseModel):
    dataset: str
    k: int
    seed: int = 0
    init_method: Literal["random", "kmeans++"] = "random"


class RunResponse(BaseModel):
    trajectory: list[HalfStep]
    silhouette: float | None
    inertia: float | None


# ── K-means helpers ────────────────────────────────────────────────────────

def _assign(X: np.ndarray, centroids: np.ndarray) -> np.ndarray:
    dists = np.linalg.norm(X[:, None] - centroids[None, :], axis=2)
    return np.argmin(dists, axis=1)


def _update(X: np.ndarray, assignments: np.ndarray, k: int, prev: np.ndarray) -> np.ndarray:
    centroids = prev.copy()
    for c in range(k):
        mask = assignments == c
        if mask.any():
            centroids[c] = X[mask].mean(axis=0)
    return centroids


def _kmeans_pp_init(X: np.ndarray, k: int, seed: int) -> np.ndarray:
    rng = np.random.RandomState(seed)
    idx = rng.randint(0, len(X))
    centroids = [X[idx]]
    for _ in range(k - 1):
        dists = np.min(
            np.stack([np.sum((X - c) ** 2, axis=1) for c in centroids]), axis=0
        )
        probs = dists / dists.sum()
        idx = rng.choice(len(X), p=probs)
        centroids.append(X[idx])
    return np.array(centroids)


def _kmeans_trajectory(X: np.ndarray, k: int, seed: int, init_method: str = "random") -> list[HalfStep]:
    if init_method == "kmeans++":
        centroids = _kmeans_pp_init(X, k, seed)
    else:
        rng = np.random.RandomState(seed)
        indices = rng.choice(len(X), k, replace=False)
        centroids = X[indices].copy()

    trajectory: list[HalfStep] = [
        HalfStep(phase="init", iteration=0, centroids=centroids.tolist(),
                 assignments=[], converged=False)
    ]

    prev_assignments: np.ndarray | None = None
    for iteration in range(1, 51):
        assignments = _assign(X, centroids)
        converged = prev_assignments is not None and bool(np.array_equal(assignments, prev_assignments))
        trajectory.append(HalfStep(
            phase="assign", iteration=iteration,
            centroids=centroids.tolist(), assignments=assignments.tolist(),
            converged=converged,
        ))
        if converged:
            break

        centroids = _update(X, assignments, k, centroids)
        trajectory.append(HalfStep(
            phase="update", iteration=iteration,
            centroids=centroids.tolist(), assignments=assignments.tolist(),
            converged=False,
        ))
        prev_assignments = assignments

    return trajectory


# ── Endpoints ──────────────────────────────────────────────────────────────

@router.post("/init", response_model=InitResponse)
def init(req: InitRequest) -> InitResponse:
    X = _DATASETS.get(req.dataset, _DATASETS["blobs"])
    best = _BEST_K.get(req.dataset, _BEST_K["blobs"])
    return InitResponse(
        points=X.tolist(),
        elbow_inertia=_ELBOW.get(req.dataset, _ELBOW["blobs"]),
        silhouette_scores=_SILHOUETTE.get(req.dataset, _SILHOUETTE["blobs"]),
        best_k_elbow=best["elbow"],
        best_k_silhouette=best["silhouette"],
    )


@router.post("/run", response_model=RunResponse)
def run(req: RunRequest) -> RunResponse:
    X = _DATASETS.get(req.dataset, _DATASETS["blobs"])
    k = max(1, min(req.k, 8))
    trajectory = _kmeans_trajectory(X, k, req.seed, req.init_method)

    final_step = trajectory[-1]
    sil: float | None = None
    inertia: float | None = None

    if final_step.assignments:
        assignments_arr = np.array(final_step.assignments)
        centroids_arr = np.array(final_step.centroids)
        inertia = float(np.sum((X - centroids_arr[assignments_arr]) ** 2))
        if k >= 2 and len(np.unique(assignments_arr)) >= 2:
            sil = float(silhouette_score(X, assignments_arr))

    return RunResponse(trajectory=trajectory, silhouette=sil, inertia=inertia)
