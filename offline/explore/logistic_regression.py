"""Prototype for the logistic_regression demo.

Validates the client-side compute before the interactive demo is built:
- 2D synthetic binary scenarios (reusing the neural-network demo parameters),
- a pre-trained logistic-regression neuron (sigmoid over z = w.x + b) fit by
  plain batch gradient descent on cross-entropy (mirrors what the JS will do),
- the raw linear-score field (Hook) vs. the sigmoid probability field (Exploration),
- the cross-entropy loss explorer for y=0 vs y=1, contrasted with MSE (Aha).

Run: .venv/Scripts/python offline/explore/logistic_regression.py
"""

# %% Setup
from enum import StrEnum
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

PLOT_DIR = Path(__file__).resolve().parent.parent / "plots" / "logistic_regression"
PLOT_DIR.mkdir(parents=True, exist_ok=True)

DATA_RANGE = 6.0  # data occupies [-6, 6]^2, matching neural_network.py
SEED = 42


class Scenario(StrEnum):
    BLOBS = "blobs"    # two Gaussian clouds, linearly separable -> LR shines
    MOONS = "moons"    # mostly separable, slight curvature
    CIRCLE = "circle"  # inner vs outer ring, NOT linearly separable
    XOR = "xor"        # 2x2 alternating, NOT linearly separable


SCENARIO = Scenario.XOR  # <- change only this line

# Colors consistent with the neural_network demo (blue class 0, orange class 1).
C0, C1 = "#3a7fc1", "#e07b39"
LINE_COLOR = "#4a90d9"
ANNOT_COLOR = "#e05c3a"

print(f"scenario: {SCENARIO}")
print(f"plot dir: {PLOT_DIR}")


# %% Generate data (generators mirror offline/compute/neural_network.py)
def gen_blobs(n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Two Gaussian clouds at x=-2.5 / x=+2.5; linearly separable."""
    X, y = [], []
    for i in range(n):
        cls = 0 if i < n // 2 else 1
        cx = -2.5 if cls == 0 else 2.5
        dx, dy = rng.standard_normal(2)
        X.append([cx + dx * 1.2, dy * 1.2])
        y.append(cls)
    return np.array(X), np.array(y)


def gen_moons(n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Two interleaving half-moons; mostly separable with curvature."""
    X, y = [], []
    half = n // 2
    R, d, noise = 4.0, 1.5, 0.35
    for _ in range(half):
        t = rng.random() * np.pi
        nx, ny = rng.standard_normal(2)
        X.append([-d + R * np.cos(t) + nx * noise, R * np.sin(t) + ny * noise])
        y.append(0)
    for _ in range(n - half):
        t = rng.random() * np.pi
        nx, ny = rng.standard_normal(2)
        X.append([d + R * np.cos(t + np.pi) + nx * noise, -R * np.sin(t) + ny * noise])
        y.append(1)
    return np.array(X), np.array(y)


def gen_circle(n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Inner disk vs outer ring; not linearly separable."""
    X, y = [], []
    for _ in range(n):
        inner = rng.random() < 0.5
        r = rng.random() * 2.2 if inner else 3.2 + rng.random() * 2.2
        theta = rng.random() * 2 * np.pi
        nx, ny = rng.standard_normal(2)
        X.append([r * np.cos(theta) + nx * 0.15, r * np.sin(theta) + ny * 0.15])
        y.append(0 if inner else 1)
    return np.array(X), np.array(y)


def gen_xor(n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Four clusters in a 2x2 grid, alternating class; not linearly separable."""
    X, y = [], []
    for _ in range(n):
        qx = 1 if rng.random() > 0.5 else -1
        qy = 1 if rng.random() > 0.5 else -1
        dx, dy = rng.standard_normal(2)
        X.append([qx * (2 + rng.random() * 2) + dx * 0.4,
                  qy * (2 + rng.random() * 2) + dy * 0.4])
        y.append(1 if qx * qy > 0 else 0)
    return np.array(X), np.array(y)


_GENERATORS = {
    Scenario.BLOBS: gen_blobs,
    Scenario.MOONS: gen_moons,
    Scenario.CIRCLE: gen_circle,
    Scenario.XOR: gen_xor,
}

rng = np.random.default_rng(SEED)
X, y = _GENERATORS[SCENARIO](200, rng)
print(f"X shape: {X.shape}, y balance: {int(y.sum())}/{len(y)} positive")
print(f"x1 range: [{X[:, 0].min():.2f}, {X[:, 0].max():.2f}], "
      f"x2 range: [{X[:, 1].min():.2f}, {X[:, 1].max():.2f}]")


# %% Fit logistic regression by gradient descent (mirrors the JS client-side fit)
def sigmoid(z: np.ndarray) -> np.ndarray:
    """Logistic sigmoid, numerically stable."""
    return np.where(z >= 0, 1.0 / (1.0 + np.exp(-z)),
                    np.exp(z) / (1.0 + np.exp(z)))


def fit_logistic(
    X: np.ndarray, y: np.ndarray, lr: float = 0.5, n_iter: int = 2000,
) -> tuple[np.ndarray, float]:
    """Fit (w, b) minimizing cross-entropy via batch gradient descent.

    Features are standardized internally for stable steps, then the weights are
    mapped back to original coordinates so z = w.x + b uses raw x1, x2.

    Returns:
        Tuple of weight vector w (shape (2,)) and scalar bias b in raw coords.
    """
    mu, sd = X.mean(axis=0), X.std(axis=0)
    Xs = (X - mu) / sd
    w = np.zeros(X.shape[1])
    b = 0.0
    n = len(y)
    for _ in range(n_iter):
        p = sigmoid(Xs @ w + b)
        grad_w = Xs.T @ (p - y) / n
        grad_b = float((p - y).mean())
        w -= lr * grad_w
        b -= lr * grad_b
    # Un-standardize: z = w_s . (x-mu)/sd + b = (w_s/sd).x + (b - sum(w_s*mu/sd))
    w_raw = w / sd
    b_raw = b - float(np.sum(w * mu / sd))
    return w_raw, b_raw


def ce_loss(p: np.ndarray, y: np.ndarray, eps: float = 1e-12) -> float:
    """Mean cross-entropy loss."""
    p = np.clip(p, eps, 1 - eps)
    return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())


w, b = fit_logistic(X, y)
p_hat = sigmoid(X @ w + b)
acc = float(((p_hat >= 0.5).astype(int) == y).mean())
print(f"learned w = [{w[0]:.3f}, {w[1]:.3f}], b = {b:.3f}")
print(f"final CE loss = {ce_loss(p_hat, y):.4f}, accuracy = {acc:.3f}")


# %% Grid helpers for the background fields
def score_grid(res: int = 200) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (gx, gy, Z) where Z is the raw linear score z = w.x + b on a grid."""
    g = np.linspace(-DATA_RANGE, DATA_RANGE, res)
    gx, gy = np.meshgrid(g, g)
    Z = w[0] * gx + w[1] * gy + b
    return gx, gy, Z


gx, gy, Zgrid = score_grid()
print(f"raw score z range over grid: [{Zgrid.min():.2f}, {Zgrid.max():.2f}]  "
      f"(note: runs well below 0 and above 1 -> not a probability)")


# %% Figure 1: Hook - raw linear-score field vs hard step
fig, (ax_raw, ax_step) = plt.subplots(1, 2, figsize=(11, 5))

# Raw linear score: diverging colormap centered so the [0,1] band is visible.
vlim = max(abs(Zgrid.min()), abs(Zgrid.max()))
im = ax_raw.pcolormesh(gx, gy, Zgrid, cmap="coolwarm", vmin=-vlim, vmax=vlim,
                       shading="auto")
ax_raw.contour(gx, gy, Zgrid, levels=[0.0, 1.0], colors=["#333", "#333"],
               linestyles=["-", "--"], linewidths=1.2)
cbar = fig.colorbar(im, ax=ax_raw, fraction=0.046, pad=0.04)
cbar.set_label("raw score  z = w·x + b")
ax_raw.set_title(f"Linear score is unbounded  ({SCENARIO})", fontweight="bold")
ax_raw.text(0.02, 0.98, "solid = 0, dashed = 1\nfield runs < 0 and > 1",
            transform=ax_raw.transAxes, va="top", fontsize=10,
            bbox=dict(boxstyle="round", fc="white", ec="#bbb", alpha=0.85))

# Hard step (threshold at z = 0): flat, zero-gradient regions.
step = (Zgrid >= 0).astype(float)
ax_step.pcolormesh(gx, gy, step, cmap="coolwarm", vmin=0, vmax=1, shading="auto")
ax_step.set_title("Naive 'rounding' = step  (gradient = 0)", fontweight="bold")
ax_step.text(0.02, 0.98, "flat regions → gradient descent stalls",
             transform=ax_step.transAxes, va="top", fontsize=10,
             bbox=dict(boxstyle="round", fc="white", ec="#bbb", alpha=0.85))

for ax in (ax_raw, ax_step):
    ax.scatter(X[y == 0, 0], X[y == 0, 1], c=C0, s=22, edgecolor="white",
               linewidth=0.5, label="class 0", marker="o")
    ax.scatter(X[y == 1, 0], X[y == 1, 1], c=C1, s=26, edgecolor="white",
               linewidth=0.5, label="class 1", marker="s")
    ax.set_xlim(-DATA_RANGE, DATA_RANGE)
    ax.set_ylim(-DATA_RANGE, DATA_RANGE)
    ax.set_aspect("equal")
    ax.set_xlabel("$x_1$")
    ax.set_ylabel("$x_2$")

fig.tight_layout()
out = PLOT_DIR / f"logreg_hook_{SCENARIO}.png"
fig.savefig(out, dpi=130, bbox_inches="tight")
print(f"Saved {out.name}")


# %% Figure 2: Exploration - sigmoid probability field + selected-point flow
Pgrid = sigmoid(Zgrid)

# Pick a representative selected point: the most-misclassified one if any,
# else a confident-correct one, to exercise the compute-flow readout.
mis = (p_hat >= 0.5).astype(int) != y
sel_idx = int(np.argmax(np.abs(p_hat - y))) if mis.any() else int(np.argmax(p_hat))
sx, sy = X[sel_idx]
sz = float(w[0] * sx + w[1] * sy + b)
sp = float(sigmoid(np.array([sz]))[0])

fig, ax = plt.subplots(figsize=(6.5, 6))
im = ax.pcolormesh(gx, gy, Pgrid, cmap="coolwarm", vmin=0, vmax=1, shading="auto")
ax.contour(gx, gy, Pgrid, levels=[0.5], colors=["#222"], linewidths=1.6)
cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
cbar.set_label(r"$\hat{p} = \sigma(z) \in (0, 1)$")
ax.scatter(X[y == 0, 0], X[y == 0, 1], c=C0, s=22, edgecolor="white",
           linewidth=0.5, marker="o")
ax.scatter(X[y == 1, 0], X[y == 1, 1], c=C1, s=26, edgecolor="white",
           linewidth=0.5, marker="s")
ax.scatter([sx], [sy], s=240, facecolor="none", edgecolor="#111", linewidth=2.2,
           zorder=5)
ax.annotate(f"selected point\n$x_1$={sx:.2f}, $x_2$={sy:.2f}\n"
            f"$z$={sz:.2f}  →  $\\hat{{p}}$={sp:.3f}\ntrue y={int(y[sel_idx])}",
            xy=(sx, sy), xytext=(0.02, 0.02), textcoords="axes fraction",
            fontsize=10, color="#111",
            bbox=dict(boxstyle="round", fc="white", ec="#bbb", alpha=0.9),
            arrowprops=dict(arrowstyle="->", color="#111", lw=1.2))
ax.set_title(f"Sigmoid probability field, boundary at p=0.5  ({SCENARIO})",
             fontweight="bold")
ax.set_xlim(-DATA_RANGE, DATA_RANGE)
ax.set_ylim(-DATA_RANGE, DATA_RANGE)
ax.set_aspect("equal")
ax.set_xlabel("$x_1$")
ax.set_ylabel("$x_2$")
fig.tight_layout()
out = PLOT_DIR / f"logreg_sigmoid_field_{SCENARIO}.png"
fig.savefig(out, dpi=130, bbox_inches="tight")
print(f"Saved {out.name}")
print(f"compute flow for selected point: "
      f"x=({sx:.2f},{sy:.2f}) -> z={sz:.3f} -> p_hat={sp:.3f} (true y={int(y[sel_idx])})")


# %% Figure 3: Aha - cross-entropy loss explorer, y=0 vs y=1, vs MSE
P_MIN, P_MAX, Y_MAX = 0.001, 0.999, 5.0
pp = np.linspace(P_MIN, P_MAX, 500)


def ce_curve(p: np.ndarray, y_true: float) -> np.ndarray:
    """Per-sample cross-entropy as a function of predicted probability."""
    return -(y_true * np.log(p) + (1 - y_true) * np.log(1 - p))


def mse_curve(p: np.ndarray, y_true: float) -> np.ndarray:
    """Per-sample squared error as a function of predicted probability."""
    return (y_true - p) ** 2


fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), sharey=True)
for ax, y_true in zip(axes, (1.0, 0.0)):
    ce = np.clip(ce_curve(pp, y_true), 0, Y_MAX + 0.5)
    mse = mse_curve(pp, y_true)
    ax.plot(pp, ce, color=LINE_COLOR, lw=2.5, label=r"CE: $-\log$ term")
    ax.plot(pp, mse, color="#888", lw=2.0, ls="--", label=r"MSE: $(y-\hat{p})^2$")

    # confident-correct vs confident-wrong markers
    p_corr = 0.95 if y_true == 1 else 0.05
    p_wrong = 0.05 if y_true == 1 else 0.95
    for p_m, txt, dx in [(p_corr, "correct & confident\n→ ~0 loss", 0.0),
                         (p_wrong, "wrong & confident\n→ loss → ∞", 0.0)]:
        ax.plot(p_m, np.clip(ce_curve(np.array([p_m]), y_true), 0, Y_MAX)[0],
                "o", color=ANNOT_COLOR, ms=6, zorder=4)
    ax.axhline(0, color="#ccc", lw=1)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, Y_MAX)
    ax.set_xlabel(r"predicted probability $\hat{p}$")
    ax.set_title(f"True label  y = {int(y_true)}", fontweight="bold")
    ax.legend(loc="upper center", frameon=False, fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
axes[0].set_ylabel("loss")
axes[0].annotate("min at p̂→1", xy=(0.95, 0.05), xytext=(0.55, 1.2),
                 fontsize=10, color=ANNOT_COLOR,
                 arrowprops=dict(arrowstyle="->", color=ANNOT_COLOR))
axes[1].annotate("min at p̂→0", xy=(0.05, 0.05), xytext=(0.1, 1.2),
                 fontsize=10, color=ANNOT_COLOR,
                 arrowprops=dict(arrowstyle="->", color=ANNOT_COLOR))
fig.suptitle("Cross-entropy mirrors with y; MSE stays bounded (under-penalizes)",
             fontweight="bold")
fig.tight_layout()
out = PLOT_DIR / "logreg_cross_entropy.png"
fig.savefig(out, dpi=130, bbox_inches="tight")
print(f"Saved {out.name}")

# Numeric sanity: confident-wrong CE vs MSE gap
for y_true in (1.0, 0.0):
    p_wrong = 0.02 if y_true == 1 else 0.98
    print(f"y={int(y_true)}, confident-wrong p_hat={p_wrong}: "
          f"CE={ce_curve(np.array([p_wrong]), y_true)[0]:.2f}  "
          f"MSE={mse_curve(np.array([p_wrong]), y_true)[0]:.2f}")


# %% Figure 4: Can w=(1,-1) beat the CE-optimised solution? — bias sweep
# Hypothesis: a 45° line (w=(1,-1), varying b) finds higher accuracy than GD.
# Proof-check: sweep b and record both accuracy and CE.
#
# What the sweep reveals:
#   w=(1,-1), b≈2 correctly classifies Q1+Q2+Q3 and only fails on Q4 (~75% acc).
#   But it predicts p≈1 for Q4 (class 0) → CE → ∞ for those points.
#   GD avoids this: it learns w≈0, outputting p≈prior everywhere — low CE but
#   only 54% accuracy (predicting the majority class for all points).
#   CE does NOT optimise accuracy; it penalises confident wrong predictions so
#   heavily that the optimizer prefers a useless constant predictor over a
#   boundary that gets 3 of 4 quadrants right but is confident on the 4th.
W_MANUAL = np.array([1.0, -1.0])
B_SWEEP = np.linspace(-12, 12, 600)

acc_sweep = np.array([
    float(((sigmoid(X @ W_MANUAL + b_) >= 0.5).astype(int) == y).mean())
    for b_ in B_SWEEP
])
ce_sweep = np.array([ce_loss(sigmoid(X @ W_MANUAL + b_), y) for b_ in B_SWEEP])

best_b_acc = float(B_SWEEP[np.argmax(acc_sweep)])
best_acc_manual = float(acc_sweep.max())
best_b_ce = float(B_SWEEP[np.argmin(ce_sweep)])
best_ce_manual = float(ce_sweep.min())
gd_ce = ce_loss(p_hat, y)

print(f"\nw=(1,-1) sweep vs GD solution  (scenario: {SCENARIO})")
print(f"  manual best accuracy : {best_acc_manual:.3f}  at b={best_b_acc:.2f}")
print(f"  GD accuracy          : {acc:.3f}")
print(f"  manual min CE        : {best_ce_manual:.4f}  at b={best_b_ce:.2f}")
print(f"  GD CE                : {gd_ce:.4f}")

fig, (ax_acc, ax_ce) = plt.subplots(1, 2, figsize=(11, 4))
for ax, vals, gd_val, lbl, best_b in [
    (ax_acc, acc_sweep, acc, "accuracy", best_b_acc),
    (ax_ce,  ce_sweep, gd_ce, "CE loss", best_b_ce),
]:
    ax.plot(B_SWEEP, vals, color=LINE_COLOR, lw=2, label="w=(1,−1), swept b")
    ax.axhline(gd_val, color=ANNOT_COLOR, lw=1.5, ls="--",
               label=f"GD solution ({gd_val:.3f})")
    ax.axvline(best_b, color="#aaa", lw=1.0, ls=":")
    ax.set_xlabel("bias  b")
    ax.set_ylabel(lbl)
    ax.legend(frameon=False, fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)

ax_acc.set_title("Accuracy vs b  [w=(1,−1)]", fontweight="bold")
ax_acc.set_ylim(0, 1)
ax_ce.set_title("CE loss vs b  [w=(1,−1)]", fontweight="bold")
fig.suptitle(
    f"w=(1,−1) beats GD on accuracy but not CE — GD collapses to constant p≈prior  ({SCENARIO})",
    fontweight="bold",
)
fig.tight_layout()
out = PLOT_DIR / f"logreg_manual_sweep_{SCENARIO}.png"
fig.savefig(out, dpi=130, bbox_inches="tight")
print(f"Saved {out.name}")


# %% Figure 5: CE loss surface over weight space (w1, w2) — class-split view
# For every (w1, w2) on a grid (b fixed at 0), compute:
#   CE_1: mean -log p  over class-1 points  (squares want p → 1)
#   CE_0: mean -log(1-p) over class-0 points (circles want p → 0)
#   CE_total: mean cross-entropy over all points
# For XOR the four clusters exert pulls in four opposing directions; CE_1 and
# CE_0 each have two-lobed bowls that cancel in the total, leaving the minimum
# at w≈(0,0) — which is where GD ends up.
RES_W = 160
W_LIM = 2.5
w1_ax = np.linspace(-W_LIM, W_LIM, RES_W)
w2_ax = np.linspace(-W_LIM, W_LIM, RES_W)
W1g, W2g = np.meshgrid(w1_ax, w2_ax)  # (RES_W, RES_W)

# Logit for every data point at every weight-grid cell: shape (n, RES_W, RES_W)
Z_wgrid = X[:, 0, None, None] * W1g[None] + X[:, 1, None, None] * W2g[None]
P_wgrid = np.clip(sigmoid(Z_wgrid), 1e-12, 1 - 1e-12)

mask1, mask0 = y == 1, y == 0
CE_class1 = -np.log(P_wgrid[mask1]).mean(axis=0)       # (RES_W, RES_W)
CE_class0 = -np.log(1 - P_wgrid[mask0]).mean(axis=0)   # (RES_W, RES_W)
CE_total = (
    -(y[:, None, None] * np.log(P_wgrid)
      + (1 - y[:, None, None]) * np.log(1 - P_wgrid))
).mean(axis=0)

# Value at GD solution and at w=(1,-1) for a sanity cross-check
_gd_ce1  = float(-np.log(sigmoid(X[mask1] @ w)).mean())
_gd_ce0  = float(-np.log(1 - sigmoid(X[mask0] @ w)).mean())
_man_ce1 = float(-np.log(sigmoid(X[mask1] @ W_MANUAL)).mean())
_man_ce0 = float(-np.log(1 - sigmoid(X[mask0] @ W_MANUAL)).mean())
print(f"\nCE breakdown at GD solution  (w≈0):     CE_1={_gd_ce1:.3f}  CE_0={_gd_ce0:.3f}  "
      f"total={ce_loss(p_hat, y):.3f}")
print(f"CE breakdown at w=(1,−1), b=0:          CE_1={_man_ce1:.3f}  CE_0={_man_ce0:.3f}  "
      f"total={ce_loss(sigmoid(X @ W_MANUAL), y):.3f}")

CLIP_CE = 3.5
panels = [
    (np.clip(CE_class1, 0, CLIP_CE), f"CE from class-1 (squares, y=1)\nn={mask1.sum()}", "YlOrRd"),
    (np.clip(CE_class0, 0, CLIP_CE), f"CE from class-0 (circles, y=0)\nn={mask0.sum()}", "YlGnBu"),
    (np.clip(CE_total,  0, CLIP_CE), "Total CE\n(mean over all points)", "viridis_r"),
]

fig, axes = plt.subplots(1, 3, figsize=(14, 4.8))
ray_end = W_LIM / np.sqrt(2)  # unit-normalised direction (1,-1) scaled to grid edge

for ax, (surf, title, cmap) in zip(axes, panels):
    im = ax.pcolormesh(W1g, W2g, surf, cmap=cmap, shading="auto")
    ax.contour(W1g, W2g, surf, levels=7, colors="white", linewidths=0.55, alpha=0.45)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    # GD solution marker
    ax.plot(w[0], w[1], "w*", ms=12, zorder=6)
    ax.annotate("GD ≈ (0,0)", xy=(w[0], w[1]), xytext=(0.55, 0.92),
                textcoords="axes fraction", color="white", fontsize=8,
                arrowprops=dict(arrowstyle="->", color="white", lw=1.0))

    # w=(1,-1) direction ray
    ax.plot([0, ray_end], [0, -ray_end], color="white", lw=1.4, ls="--", zorder=5)
    ax.text(ray_end * 0.82, -ray_end * 0.72, "w=(1,−1)", color="white",
            fontsize=8, ha="left", va="bottom")

    # Axis guides
    ax.axhline(0, color="white", lw=0.4, alpha=0.25)
    ax.axvline(0, color="white", lw=0.4, alpha=0.25)
    ax.set_title(title, fontweight="bold")
    ax.set_xlabel("$w_1$")
    ax.set_ylabel("$w_2$")
    ax.set_aspect("equal")

fig.suptitle(
    f"CE loss surface over weight space (b=0 fixed)  |  scenario: {SCENARIO}\n"
    "Each class pulls in opposing directions → total CE is flattest at w≈(0,0)",
    fontweight="bold",
)
fig.tight_layout()
out = PLOT_DIR / f"logreg_ce_surface_{SCENARIO}.png"
fig.savefig(out, dpi=130, bbox_inches="tight")
print(f"Saved {out.name}")


# %% Done
print("\nAll figures saved to", PLOT_DIR)
plt.show()
