from itertools import combinations

import numpy as np


def solve(xs: np.ndarray, ys: np.ndarray) -> tuple[float, float]:
    """Minimize sum of absolute residuals (L1). Returns (slope, intercept).

    LAD optimum always passes through 2 data points (LP vertex property),
    so enumerate all C(n,2) candidate lines and pick the minimum-loss one.
    O(n^2) — fast enough for canvas-scale point counts (n <= ~100).
    """
    best_loss, best_m, best_b = np.inf, 0.0, 0.0
    for i, j in combinations(range(len(xs)), 2):
        dx = xs[j] - xs[i]
        if dx == 0:
            continue
        m = (ys[j] - ys[i]) / dx
        b = ys[i] - m * xs[i]
        loss = float(np.sum(np.abs(ys - (m * xs + b))))
        if loss < best_loss:
            best_loss, best_m, best_b = loss, m, b
    return best_m, best_b
