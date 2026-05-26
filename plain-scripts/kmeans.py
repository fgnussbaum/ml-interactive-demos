"""
K-Means Clustering proto script.

Teaches how k-means partitions unlabeled data by alternating between assigning
points to the nearest centroid and recomputing centroid positions. Reproduces
the step-through trajectory, elbow curve, and silhouette score from the demo.

Run:  .venv/Scripts/python plain-scripts/kmeans.py
"""
from __future__ import annotations

from enum import StrEnum
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn import __version__ as sk_version
from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs, make_moons
from sklearn.metrics import silhouette_score


class Scenario(StrEnum):
    BLOBS       = "blobs"        # tight, well-separated clusters
    OVERLAPPING = "overlapping"  # loose, overlapping clusters
    RINGS       = "rings"        # non-convex crescent shapes
    MANY_BLOBS  = "many_blobs"   # 5 well-separated clusters — happy path with k > 3
    UNEQUAL     = "unequal"      # 4 clusters with very unequal sizes — failure mode


SCENARIO = Scenario.BLOBS  # ← change only this line

# ── Setup ──────────────────────────────────────────────────────────────────

PLOTS = Path("plots/kmeans/")
PLOTS.mkdir(parents=True, exist_ok=True)
COLORS = ["#636EFA", "#EF553B", "#00CC96", "#AB63FA", "#FFA15A", "#19D3F3", "#FF6692", "#B6E880"]

#%% Setup

print(f"Scenario: {SCENARIO}")

#%% Datasets

def _scale(X: np.ndarray) -> np.ndarray:
    lo, hi = X.min(axis=0), X.max(axis=0)
    span = np.where(hi - lo > 0, hi - lo, 1.0)
    return (X - (lo + hi) / 2) / span * 6.0


if SCENARIO == Scenario.BLOBS:
    X = _scale(make_blobs(n_samples=150, centers=3, cluster_std=0.8, random_state=42)[0])
    K = 3
elif SCENARIO == Scenario.OVERLAPPING:
    X = _scale(make_blobs(n_samples=150, centers=3, cluster_std=1.8, random_state=7)[0])
    K = 3
elif SCENARIO == Scenario.RINGS:
    X = _scale(make_moons(n_samples=150, noise=0.1, random_state=42)[0])
    K = 2
elif SCENARIO == Scenario.MANY_BLOBS:
    X = _scale(make_blobs(n_samples=250, centers=5, cluster_std=0.7, random_state=42)[0])
    K = 5
else:  # UNEQUAL
    X = _scale(make_blobs(n_samples=[150, 25, 25, 25], cluster_std=0.8, random_state=42)[0])
    K = 4

print(f"  {SCENARIO}: shape={X.shape}, x∈[{X[:,0].min():.2f}, {X[:,0].max():.2f}], y∈[{X[:,1].min():.2f}, {X[:,1].max():.2f}]")


#%% K-means helpers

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


def kmeans_trajectory(X: np.ndarray, k: int, seed: int = 0) -> list[dict]:
    """Build the sequence of half-steps identical to the backend trajectory.

    Args:
        X: Data points, shape (n, 2).
        k: Number of clusters.
        seed: Random seed for initial centroid selection.

    Returns:
        List of step dicts with keys: phase, iteration, centroids, assignments, converged.
    """
    rng = np.random.RandomState(seed)
    centroids = X[rng.choice(len(X), k, replace=False)].copy()
    steps: list[dict] = [
        dict(phase="init", iteration=0, centroids=centroids.copy(),
             assignments=np.array([], dtype=int), converged=False)
    ]
    prev_assignments: np.ndarray | None = None
    for iteration in range(1, 51):
        assignments = _assign(X, centroids)
        converged = prev_assignments is not None and bool(np.array_equal(assignments, prev_assignments))
        steps.append(dict(phase="assign", iteration=iteration, centroids=centroids.copy(),
                          assignments=assignments.copy(), converged=converged))
        if converged:
            break
        centroids = _update(X, assignments, k, centroids)
        steps.append(dict(phase="update", iteration=iteration, centroids=centroids.copy(),
                          assignments=assignments.copy(), converged=False))
        prev_assignments = assignments
    return steps


# Sanity check: must converge within 50 iterations
_smoke = kmeans_trajectory(X, k=K, seed=0)
assert _smoke[-1]["phase"] == "assign", "expected convergence on assign step"
assert _smoke[-1]["converged"], "trajectory did not converge"
print(f"trajectory ok: {len(_smoke)} steps, converged at iteration {_smoke[-1]['iteration']}")


#%% Plot: trajectory snapshots

def plot_trajectory(X: np.ndarray, k: int = 3, seed: int = 0) -> None:
    """Save one PNG per trajectory step (init, assign, update, …, converged).

    Args:
        X: Data points, shape (n, 2).
        k: Number of clusters.
        seed: Random seed.
    """
    steps = kmeans_trajectory(X, k, seed)
    for i, step in enumerate(steps):
        a_arr: np.ndarray = step["assignments"]
        c_arr: np.ndarray = step["centroids"]
        pt_colors = [COLORS[a % len(COLORS)] for a in a_arr] if len(a_arr) else ["#aaaaaa"] * len(X)

        fig, ax = plt.subplots(figsize=(4, 4), constrained_layout=True)
        ax.scatter(X[:, 0], X[:, 1], c=pt_colors, s=25, alpha=0.7, linewidths=0)
        ax.scatter(c_arr[:, 0], c_arr[:, 1],
                   c=[COLORS[j % len(COLORS)] for j in range(k)],
                   s=150, marker="X", edgecolors="black", linewidths=1, zorder=5)
        label = f"iter {step['iteration']} — {step['phase']}"
        if step["converged"]:
            label += " ✓"
        ax.set_title(f"K-Means · {SCENARIO} · k={k}\n{label}", fontsize=9)
        ax.set_xlim(-4, 4); ax.set_ylim(-4, 4)
        ax.set_aspect("equal"); ax.axis("off")

        out = PLOTS / f"kmeans_trajectory_{SCENARIO}_k{k}_step{i:02d}.png"
        fig.savefig(out, dpi=150)
        plt.close(fig)
        print(f"Saved: {out}")


plot_trajectory(X, k=K, seed=0)


#%% Plot: elbow curve + silhouette

def _best_k_elbow(ks: list[int], inertias: list[float]) -> int:
    """Return the k at the elbow via max perpendicular distance (kneedle method).

    Args:
        ks: k values.
        inertias: Corresponding inertia values.

    Returns:
        k at the elbow point.
    """
    x = np.array(ks, dtype=float)
    y = np.array(inertias, dtype=float)
    # normalise to [0, 1] so x and y distances are comparable
    x_n = (x - x[0]) / (x[-1] - x[0])
    y_n = (y - y[0]) / (y[-1] - y[0])
    # vector from first to last point
    dx, dy = x_n[-1] - x_n[0], y_n[-1] - y_n[0]
    norm = np.hypot(dx, dy)
    # perpendicular distance of each point from that line
    distances = np.abs(dy * x_n - dx * y_n + x_n[-1] * y_n[0] - y_n[-1] * x_n[0]) / norm
    return int(ks[int(np.argmax(distances))])


def plot_elbow_and_silhouette(X: np.ndarray) -> None:
    """Save elbow curve and silhouette-vs-k panel, auto-highlighting best k.

    Best k for elbow is detected via the kneedle method (max perpendicular
    distance). Best k for silhouette is the argmax.

    Args:
        X: Data points, shape (n, 2).
    """
    k_range = range(1, 9)
    inertias: list[float] = []
    silhouettes: list[float | None] = []
    for k in k_range:
        km = KMeans(n_clusters=k, n_init=5, random_state=42).fit(X)
        inertias.append(float(km.inertia_))
        if k >= 2 and len(np.unique(km.labels_)) >= 2:
            silhouettes.append(float(silhouette_score(X, km.labels_)))
        else:
            silhouettes.append(None)

    ks = list(k_range)
    sil_ks = [k for k, s in zip(ks, silhouettes) if s is not None]
    sil_vals = [s for s in silhouettes if s is not None]

    best_k_elbow = _best_k_elbow(ks, inertias)
    best_k_sil = sil_ks[int(np.argmax(sil_vals))]

    fig, (ax_elbow, ax_sil) = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)

    ax_elbow.plot(ks, inertias, "o-", color="#636EFA", linewidth=2, markersize=6)
    ax_elbow.scatter([best_k_elbow], [inertias[best_k_elbow - 1]],
                     color="#EF553B", s=120, zorder=5, label=f"elbow k={best_k_elbow}")
    ax_elbow.set_xlabel("k"); ax_elbow.set_ylabel("Inertia (WCSS)")
    ax_elbow.set_title(f"Elbow curve — {SCENARIO}")
    ax_elbow.legend()

    ax_sil.plot(sil_ks, sil_vals, "o-", color="#636EFA", linewidth=2, markersize=6)
    sil_best_idx = sil_ks.index(best_k_sil)
    ax_sil.scatter([best_k_sil], [sil_vals[sil_best_idx]],
                   color="#EF553B", s=120, zorder=5, label=f"best k={best_k_sil}")
    ax_sil.axhline(0.5, color="#aaaaaa", linestyle="--", linewidth=1, label="0.5 threshold")
    ax_sil.set_xlabel("k"); ax_sil.set_ylabel("Silhouette score")
    ax_sil.set_title(f"Silhouette vs k — {SCENARIO}")
    ax_sil.legend()

    fig.suptitle(f"Elbow & Silhouette · {SCENARIO}", fontsize=11)
    out = PLOTS / f"kmeans_elbow_{SCENARIO}.png"
    fig.savefig(out, dpi=150)
    plt.show()
    plt.close(fig)
    print(f"Saved: {out} | elbow k={best_k_elbow} | silhouette k={best_k_sil} ({sil_vals[sil_best_idx]:.3f})")


plot_elbow_and_silhouette(X)


#%% Plot: Voronoi regions (convergence)

def plot_voronoi(X: np.ndarray, k: int = 3, seed: int = 0) -> None:
    """Save filled Voronoi decision-region plot for converged K-means centroids.

    Args:
        X: Data points, shape (n, 2).
        k: Number of clusters.
        seed: Random seed.
    """
    from matplotlib.colors import ListedColormap

    steps = kmeans_trajectory(X, k, seed)
    final = steps[-1]
    centroids = np.array(final["centroids"])
    assignments = final["assignments"]

    grid_n = 300
    xs = np.linspace(-4, 4, grid_n)
    ys = np.linspace(-4, 4, grid_n)
    xx, yy = np.meshgrid(xs, ys)
    grid_pts = np.column_stack([xx.ravel(), yy.ravel()])
    zz = _assign(grid_pts, centroids).reshape(grid_n, grid_n)

    cmap = ListedColormap([COLORS[i % len(COLORS)] for i in range(k)])

    fig, ax = plt.subplots(figsize=(5, 5), constrained_layout=True)
    ax.pcolormesh(xx, yy, zz, cmap=cmap, alpha=0.2, shading="auto")
    pt_colors = [COLORS[a % len(COLORS)] for a in assignments]
    ax.scatter(X[:, 0], X[:, 1], c=pt_colors, s=25, alpha=0.8, linewidths=0, zorder=3)
    ax.scatter(centroids[:, 0], centroids[:, 1],
               c=[COLORS[i % len(COLORS)] for i in range(k)],
               s=150, marker="X", edgecolors="black", linewidths=1, zorder=5)
    ax.set_xlim(-4, 4); ax.set_ylim(-4, 4)
    ax.set_aspect("equal"); ax.axis("off")
    ax.set_title(f"Voronoi regions · {SCENARIO} · k={k}", fontsize=10)

    out = PLOTS / f"kmeans_voronoi_{SCENARIO}_k{k}.png"
    fig.savefig(out, dpi=150)
    plt.show()
    plt.close(fig)
    print(f"Saved: {out}")


plot_voronoi(X, k=K, seed=0)