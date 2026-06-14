"""
K-Means Clustering proto script.

Teaches how k-means partitions unlabeled data by alternating between assigning
points to the nearest centroid and recomputing centroid positions. Reproduces
the step-through trajectory, elbow curve, and silhouette score from the demo.

Run:  .venv/Scripts/python scripts/kmeans.py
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
    ELONGATED   = "elongated"    # anisotropic blobs, spherical assumption violated
    OUTLIER     = "outlier"      # compact clusters + outliers, centroid dragged off-center


SCENARIO = Scenario.UNEQUAL  # ← change only this line
SEED     = 8                     # ← change only this line

# ── Setup ──────────────────────────────────────────────────────────────────

PLOTS = Path("plots/kmeans/")
PLOTS.mkdir(parents=True, exist_ok=True)
COLORS = plt.rcParams["axes.prop_cycle"].by_key()["color"]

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
elif SCENARIO == Scenario.ELONGATED:
    _T = np.array([[0.60834549, -0.63667341], [-0.40887718, 0.85253229]])
    X = _scale(make_blobs(n_samples=300, centers=3, random_state=170)[0] @ _T)
    K = 3
elif SCENARIO == Scenario.OUTLIER:
    _pts = np.vstack([
        make_blobs(n_samples=[80, 20], centers=[[-2.0, 0.0], [2.0, 0.0]],
                   cluster_std=0.5, random_state=42)[0],
        np.array([[7.0, 5.0], [8.0, 5.0], [7.5, 6.0], [8.5, 5.5]]),
    ])
    X, K = _scale(_pts), 2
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
_smoke = kmeans_trajectory(X, k=K, seed=SEED)
assert _smoke[-1]["phase"] == "assign", "expected convergence on assign step"
assert _smoke[-1]["converged"], "trajectory did not converge"
print(f"trajectory ok: {len(_smoke)} steps, converged at iteration {_smoke[-1]['iteration']}")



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
        km = KMeans(n_clusters=k, n_init=5, random_state=SEED).fit(X)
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

    ax_elbow.plot(ks, inertias, "o-", color=COLORS[0], linewidth=2, markersize=6)
    ax_elbow.scatter([best_k_elbow], [inertias[best_k_elbow - 1]],
                     color=COLORS[1], s=120, zorder=5, label=f"elbow k={best_k_elbow}")
    # arc at the elbow point showing the bend angle between the two neighbouring segments.
    # computed in display coordinates so the arc stays circular regardless of axis scaling.
    ei = ks.index(best_k_elbow)
    p_prev = ax_elbow.transData.transform([ks[ei - 1], inertias[ei - 1]])
    p_cur  = ax_elbow.transData.transform([ks[ei],     inertias[ei]])
    p_next = ax_elbow.transData.transform([ks[ei + 1], inertias[ei + 1]])
    v1 = (p_prev - p_cur); v1 /= np.linalg.norm(v1)
    v2 = (p_next - p_cur); v2 /= np.linalg.norm(v2)
    a1 = np.arctan2(v1[1], v1[0])
    a2 = np.arctan2(v2[1], v2[0])
    delta = (a2 - a1) % (2 * np.pi)
    if delta > np.pi:
        delta -= 2 * np.pi  # take the short (interior) arc
    arc_angles = np.linspace(a1, a1 + delta, 40)
    r_px = 20
    arc_disp = p_cur + r_px * np.column_stack([np.cos(arc_angles), np.sin(arc_angles)])
    arc_data = ax_elbow.transData.inverted().transform(arc_disp)
    ax_elbow.plot(arc_data[:, 0], arc_data[:, 1],
                  color=COLORS[1], linewidth=2, zorder=6, solid_capstyle="round")
    bend_deg = np.degrees(abs(delta))
    mid_disp = p_cur + r_px * 2.2 * np.array([np.cos(a1 + delta / 2), np.sin(a1 + delta / 2)])
    mid_data = ax_elbow.transData.inverted().transform(mid_disp)
    ax_elbow.text(mid_data[0], mid_data[1], f"{bend_deg:.0f}°",
                  fontsize=10, color=COLORS[1], ha="center", va="center", zorder=7)
    ax_elbow.set_xlabel("k"); ax_elbow.set_ylabel("Inertia (WCSS)")
    ax_elbow.set_title("Elbow curve")
    ax_elbow.legend()

    ax_sil.plot(sil_ks, sil_vals, "o-", color=COLORS[0], linewidth=2, markersize=6)
    sil_best_idx = sil_ks.index(best_k_sil)
    ax_sil.scatter([best_k_sil], [sil_vals[sil_best_idx]],
                   color=COLORS[1], s=120, zorder=5, label=f"best k={best_k_sil}")
    ax_sil.axhline(0.5, color="#aaaaaa", linestyle="--", linewidth=1, label="0.5 threshold")
    ax_sil.set_xlabel("k"); ax_sil.set_ylabel("Silhouette score")
    ax_sil.set_title("Silhouette vs k")
    ax_sil.legend()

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
               s=200, marker="x", linewidths=3, zorder=5)
    ax.set_xlim(-4, 4); ax.set_ylim(-4, 4)
    ax.set_aspect("equal"); ax.axis("off")
    ax.set_title(f"Voronoi regions · {SCENARIO} · k={k}", fontsize=10)

    out = PLOTS / f"kmeans_voronoi_{SCENARIO}_k{k}.png"
    fig.savefig(out, dpi=150)
    plt.show()
    plt.close(fig)
    print(f"Saved: {out}")


plot_voronoi(X, k=K, seed=SEED)


#%% Plot: four-panel step overview (overlapping scenario)

def plot_four_panel_steps(X: np.ndarray, k: int = 3, seed: int = 0, scenario: str = "") -> None:
    """Four panels: init, first assign with membership lines, first centroid update, convergence."""
    from matplotlib.colors import ListedColormap

    steps = kmeans_trajectory(X, k, seed)
    assert len(steps) >= 3, "expected at least init + assign + update steps"
    init_step = steps[0]
    assign1   = steps[1]
    update1   = steps[2]
    final     = steps[-1]

    def _draw(ax: plt.Axes, title: str, step: dict,
              show_lines: bool = False, show_voronoi: bool = False, pt_alpha: float = 0.7) -> None:
        ax.set_aspect("equal")
        ax.set_xlim(-4, 4); ax.set_ylim(-4, 4)
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_linestyle("--"); sp.set_linewidth(0.6); sp.set_color("#cccccc")
        ax.set_title(title, fontsize=14, pad=9)

        centroids = np.array(step["centroids"])
        assigns = list(step["assignments"])

        if show_voronoi:
            grid_n = 200
            xs = np.linspace(-4, 4, grid_n)
            ys = np.linspace(-4, 4, grid_n)
            xx, yy = np.meshgrid(xs, ys)
            zz = _assign(np.column_stack([xx.ravel(), yy.ravel()]), centroids).reshape(grid_n, grid_n)
            cmap = ListedColormap([COLORS[i % len(COLORS)] for i in range(k)])
            ax.pcolormesh(xx, yy, zz, cmap=cmap, alpha=0.2, shading="auto")

        pt_col = [COLORS[a % len(COLORS)] for a in assigns] if assigns else ["#cccccc"] * len(X)

        if show_lines and assigns:
            for i in range(len(X)):
                c = centroids[assigns[i]]
                ax.plot([X[i, 0], c[0]], [X[i, 1], c[1]],
                        color="#aaaaaa", linewidth=0.8, alpha=0.45, zorder=2)

        ax.scatter(X[:, 0], X[:, 1], c=pt_col, s=25, alpha=pt_alpha, linewidths=0, zorder=3)
        ax.scatter(centroids[:, 0], centroids[:, 1],
                   c=[COLORS[i % len(COLORS)] for i in range(k)],
                   s=200, marker="x", linewidths=3, zorder=5)

    fig, axes = plt.subplots(1, 4, figsize=(14, 4.5), constrained_layout=True)
    _draw(axes[0], "(1) Initialization",           init_step)
    _draw(axes[1], "(2) First assignment",          assign1, show_lines=True)
    _draw(axes[2], "(3) Centroid recomputation",    update1, pt_alpha=0.25)
    _draw(axes[3], f"(4) Convergence (iter {final['iteration']})", final, show_voronoi=True)
    label = scenario or str(SCENARIO)

    out = PLOTS / f"kmeans_four_panel_{label}_k{k}.png"
    fig.savefig(out, dpi=150)
    plt.show()
    plt.close(fig)
    print(f"Saved: {out}")


plot_four_panel_steps(X, k=K, seed=SEED, scenario=SCENARIO)


#%% Plot: failure modes (three-panel)

def plot_failure_modes() -> None:
    """Three panels showing the three classic k-means failure modes."""
    from matplotlib.colors import ListedColormap

    _T = np.array([[0.60834549, -0.63667341], [-0.40887718, 0.85253229]])
    X_elong = _scale(make_blobs(n_samples=300, centers=3, random_state=170)[0] @ _T)

    X_unequal = _scale(make_blobs(
        n_samples=[250, 15, 15],
        centers=[[-2.0, 0.0], [4.0, 0.0], [0.0, 3.0]],
        cluster_std=[1.2, 0.3, 0.3],
        random_state=7,
    )[0])

    X_outlier = _scale(np.vstack([
        make_blobs(n_samples=[80, 20], centers=[[-2.0, 0.0], [2.0, 0.0]],
                   cluster_std=0.5, random_state=42)[0],
        np.array([[7.0, 5.0], [8.0, 5.0], [7.5, 6.0], [8.5, 5.5]]),
    ]))

    cases: list[tuple[np.ndarray, int, int, str]] = [
        (X_elong,   3, 0, "Elongated clusters"),
        (X_unequal, 3, 0, "Unequal cluster sizes"),
        (X_outlier, 2, 0, "Outliers"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), constrained_layout=True)
    for ax, (Xs, k, seed, title) in zip(axes, cases):
        steps = kmeans_trajectory(Xs, k=k, seed=seed)
        final = steps[-1]
        centroids = np.array(final["centroids"])
        assignments = final["assignments"]

        grid_n = 300
        xs_g = np.linspace(-4, 4, grid_n)
        ys_g = np.linspace(-4, 4, grid_n)
        xx, yy = np.meshgrid(xs_g, ys_g)
        zz = _assign(
            np.column_stack([xx.ravel(), yy.ravel()]), centroids
        ).reshape(grid_n, grid_n)
        cmap_k = ListedColormap([COLORS[i % len(COLORS)] for i in range(k)])
        ax.pcolormesh(xx, yy, zz, cmap=cmap_k, alpha=0.18, shading="auto")

        pt_colors = [COLORS[a % len(COLORS)] for a in assignments]
        ax.scatter(Xs[:, 0], Xs[:, 1], c=pt_colors, s=22, alpha=0.75, linewidths=0, zorder=3)
        ax.scatter(centroids[:, 0], centroids[:, 1],
                   c=[COLORS[i % len(COLORS)] for i in range(k)],
                   s=200, marker="x", linewidths=3, zorder=5)

        ax.set_xlim(-4, 4); ax.set_ylim(-4, 4)
        ax.set_aspect("equal"); ax.axis("off")
        ax.set_title(title, fontsize=12)

    fig.suptitle("K-Means Failure Modes", fontsize=14, fontweight="bold")
    out = PLOTS / "kmeans_failure_modes.png"
    fig.savefig(out, dpi=150)
    plt.show()
    plt.close(fig)
    print(f"Saved: {out}")


plot_failure_modes()