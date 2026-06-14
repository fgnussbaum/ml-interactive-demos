"""
Shapley Values (Feature Attribution) proto script.

Demonstrates post-hoc explainability using exact Shapley value computation on
the California Housing dataset (4 features). Four preset block-group samples
each tell a distinct attribution story.

Panels produced:
  1. Waterfall chart for active sample
  2. Coalition table for one feature of active sample (shows sign reversal on Rural NorCal)
  3. Multi-sample comparison: |SHAP| per sample + model feature_importances_ reference

Run:  .venv/Scripts/python scripts/shapley.py
"""
from __future__ import annotations

from itertools import combinations
from math import factorial
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
from sklearn.datasets import fetch_california_housing
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

# ── Config ─────────────────────────────────────────────────────────────────

FEATURES = ["MedInc", "HouseAge", "AveRooms", "Latitude"]
N = len(FEATURES)
T = 100   # dataset target is in $100K units → multiply for $K

# Four preset samples, each with a distinct SHAP story
SAMPLES: dict[str, dict] = {
    "Bay Area tech":  {"idx": 16171, "desc": "Max income + Bay Area → income dominates"},
    "Coastal SoCal":  {"idx": 10753, "desc": "Avg income + San Diego coast → location beats income (ranking flip)"},
    "Rural NorCal":   {"idx": 2538,  "desc": "Very poor + rural + old → sign reversal in coalition table"},
    "Old Bay Area":   {"idx": 107,   "desc": "Below-avg income + old stock + Bay Area → income is the only drag"},
}

ACTIVE_SAMPLE = "Rural NorCal"   # drives waterfall + coalition table
COALITION_FEATURE = 0            # MedInc — shows sign reversal for Rural NorCal

PLOT_DIR = Path(__file__).parent / "plots" / "shapley"
PLOT_DIR.mkdir(parents=True, exist_ok=True)

BLUE  = "#2980b9"
RED   = "#c0392b"
GRAY  = "#888888"
SAMPLE_COLORS = ["#2166ac", "#d6604d", "#1a9641", "#762a83"]


# ── 1 · Load data ──────────────────────────────────────────────────────────
#%%
housing = fetch_california_housing(as_frame=True)
X = housing.frame[FEATURES].values
y = housing.frame["MedHouseVal"].values * T   # convert to $K for display

print(f"Dataset: {X.shape[0]:,} rows  features: {FEATURES}")
print(f"Target range: ${y.min():.0f}K – ${y.max():.0f}K  median: ${np.median(y):.0f}K")


# ── 2 · Feature scatter plots ─────────────────────────────────────────────
#%%
rng_scatter = np.random.default_rng(0)
sample_idx = rng_scatter.choice(len(X), size=2000, replace=False)
X_s, y_s = X[sample_idx], y[sample_idx]

fig0, axes = plt.subplots(1, N, figsize=(12, 3.5), sharey=True)
fig0.subplots_adjust(wspace=0.05)

feat_xlabels = {
    "MedInc":   "Median income ($10K)",
    "HouseAge": "Median house age (yrs)",
    "AveRooms": "Avg rooms / household",
    "Latitude": "Latitude (°N)",
}

for ax, fi, fname in zip(axes, range(N), FEATURES):
    ax.scatter(X_s[:, fi], y_s, s=4, alpha=0.25, color="#2d7ab5", linewidths=0)
    # lowess-like trend via equal-width bins spanning the feature's full range
    order_f = np.argsort(X_s[:, fi])
    x_sorted, y_sorted = X_s[order_f, fi], y_s[order_f]
    edges = np.linspace(x_sorted[0], x_sorted[-1], 21)
    x_bin, y_bin = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        in_bin = (x_sorted >= lo) & (x_sorted <= hi)
        if in_bin.any():
            x_bin.append(x_sorted[in_bin].mean())
            y_bin.append(y_sorted[in_bin].mean())
    ax.plot(x_bin, y_bin, color="#c0392b", lw=1.5, zorder=3)
    ax.set_xlabel(feat_xlabels[fname], fontsize=8)
    if fi == 0:
        ax.set_ylabel("Median house value ($K)", fontsize=8)

fig0.suptitle("Price vs each feature  (2,000 sampled block groups · red = binned mean)", fontsize=9)
fig0.tight_layout()
fig0.savefig(PLOT_DIR / "shapley_feature_scatter.png", dpi=150)
plt.show()
print("Saved shapley_feature_scatter.png")


# ── 3 · Train model ─────────────────────────────────────────────────────────
#%%
# revert y to $100K for sklearn (model is trained in original units)
y_model = y / T

X_train, X_test, y_train, y_test = train_test_split(
    X, y_model, test_size=0.2, random_state=42
)
model = GradientBoostingRegressor(
    n_estimators=300, max_depth=4, learning_rate=0.05, random_state=42
)
model.fit(X_train, y_train)

rmse = mean_squared_error(y_test, model.predict(X_test)) ** 0.5
print(f"Model  RMSE=${rmse*T:.1f}K  R²={r2_score(y_test, model.predict(X_test)):.3f}")

MEANS: np.ndarray = X_train.mean(axis=0)
# baseline = f(feature means); guarantees Σ SHAP = f(x) - baseline exactly
BASELINE: float = float(model.predict(MEANS.reshape(1, -1))[0])
print(f"Baseline (model prediction at feature means): ${BASELINE*T:.1f}K")
print(f"feature_importances_: {dict(zip(FEATURES, model.feature_importances_.round(3)))}")


# ── 4 · Shapley computation ────────────────────────────────────────────────
#%%

def _w(s: int) -> float:
    """Shapley weight for coalition of size s with N total features."""
    return factorial(s) * factorial(N - s - 1) / factorial(N)


def _pred_coal(x: np.ndarray, mask: int) -> float:
    """Predict with features in `mask` present; others replaced by training mean."""
    xm = MEANS.copy()
    for j in range(N):
        if mask & (1 << j):
            xm[j] = x[j]
    return float(model.predict(xm.reshape(1, -1))[0])


def shap_values(x: np.ndarray) -> np.ndarray:
    """Exact Shapley values via subset enumeration. Returns shape (N,)."""
    preds = np.array([_pred_coal(x, mask) for mask in range(2 ** N)])
    sv = np.zeros(N)
    for i in range(N):
        for mask in range(2 ** N):
            if mask & (1 << i):
                continue
            s = bin(mask).count("1")
            sv[i] += _w(s) * (preds[mask | (1 << i)] - preds[mask])
    return sv


def coalition_rows(x: np.ndarray, fi: int) -> list[dict]:
    """All 2^(N-1) coalition rows for feature fi."""
    others = [j for j in range(N) if j != fi]
    rows = []
    for r in range(N):
        for subset in combinations(others, r):
            mask_wo = sum(1 << j for j in subset)
            wo = _pred_coal(x, mask_wo)
            wi = _pred_coal(x, mask_wo | (1 << fi))
            names = "{" + ", ".join(FEATURES[j] for j in sorted(subset)) + "}" if subset else "none"
            rows.append({
                "coalition": names,
                "pred_without": wo,
                "pred_with":    wi,
                "marginal":     wi - wo,
                "weight":       _w(r),
            })
    return rows


# Verify all four preset samples
print("\n--- SHAP summary for all four samples ---")
all_shap: dict[str, np.ndarray] = {}
for name, meta in SAMPLES.items():
    x = X[meta["idx"]]
    sv = shap_values(x)
    pred = float(model.predict(x.reshape(1, -1))[0])
    ok = abs((BASELINE + sv.sum()) - pred) < 1e-6
    print(f"{name:<18}  pred=${pred*T:.0f}K  sum_ok={ok}")
    print("  " + "  ".join(f"{FEATURES[i]}={sv[i]*T:+.0f}K" for i in range(N)))
    all_shap[name] = sv


# ── 5 · Waterfall chart for active sample ──────────────────────────────────
#%%

x_act = X[SAMPLES[ACTIVE_SAMPLE]["idx"]]
sv_act = all_shap[ACTIVE_SAMPLE]
pred_act = float(model.predict(x_act.reshape(1, -1))[0])

order = np.argsort(np.abs(sv_act))[::-1]

# cumulative path (baseline → ... → prediction); drives axis range, connectors
# and direction-marker sizing before any drawing happens
running_vals = [BASELINE * T]
for i in order:
    running_vals.append(running_vals[-1] + sv_act[i] * T)
base_x, pred_x = running_vals[0], running_vals[-1]
x_lo, x_hi = min(running_vals), max(running_vals)
pad = (x_hi - x_lo) * 0.12

fig, ax = plt.subplots(figsize=(8, 4.5))

bar_h = 0.6
tri_w = (x_hi - x_lo) * 0.022   # small flat direction marker at each bar's leading tip
tri_h = bar_h * 0.3

prev_y = None
for k, i in enumerate(order):
    val = sv_act[i] * T
    y = N - 1 - k
    running = running_vals[k]
    color = BLUE if val >= 0 else RED
    left = min(running, running + val)

    # waterfall connector: dashed step from the previous bar's end to this bar's start
    if prev_y is not None:
        ax.plot([running, running], [prev_y, y], color="#aaa", lw=0.8, linestyle=":", zorder=1)

    ax.barh(y=y, width=abs(val), left=left, color=color, alpha=0.85, height=bar_h)

    # small flat triangle at the leading tip, pointing in the sign's direction
    tip_x = left + abs(val) if val >= 0 else left
    tri_dx = tri_w if val >= 0 else -tri_w
    ax.add_patch(mpatches.Polygon(
        [(tip_x, y - tri_h), (tip_x, y + tri_h), (tip_x + tri_dx, y)],
        closed=True, color=color, alpha=0.85, lw=0, zorder=4
    ))

    sign_str = f"+${abs(val):.0f}K" if val >= 0 else f"-${abs(val):.0f}K"
    ax.text(left + abs(val) / 2, y, sign_str,
            ha="center", va="center", fontsize=9.5, color="white", fontweight="bold")
    prev_y = y

ax.set_xlim(x_lo - pad, x_hi + pad)

# labels sit vertically centered on their line (axes-fraction y=0.5 is the
# vertical midpoint of the full-height axvline); a backing box keeps them
# legible since the cumulative path can carry either line through the bars.
# Sides are chosen to pull the two labels apart from each other.
xaxis_t = ax.get_xaxis_transform()
base_ha = "left" if base_x >= pred_x else "right"
pred_ha = "right" if base_x >= pred_x else "left"
label_box = dict(facecolor="white", edgecolor="#ccc", alpha=0.9, pad=4)
label_color = "#222"

# baseline line
ax.axvline(base_x, color=GRAY, lw=1, linestyle="--")
ax.text(base_x, 0.5, f"baseline\n${base_x:.0f}K",
        transform=xaxis_t, ha=base_ha, va="center", fontsize=10, color=label_color, bbox=label_box)

# prediction marker
ax.axvline(pred_x, color="#222", lw=1.5, linestyle="--")
ax.text(pred_x, 0.5, f"Prediction\n${pred_x:.0f}K",
        transform=xaxis_t, ha=pred_ha, va="center", fontsize=10.5, color=label_color, bbox=label_box)

ax.set_yticks(range(N))
ax.set_yticklabels([FEATURES[i] for i in order[::-1]], fontsize=9)
ax.set_xlabel("Predicted median house value ($K)")
ax.set_title(f"Waterfall ({ACTIVE_SAMPLE})  (${pred_act*T:.0f}K)", fontsize=11)

fig.tight_layout()
fig.savefig(PLOT_DIR / "shapley_waterfall.png", dpi=150)
plt.show()
print("Saved shapley_waterfall.png")


# ── 6 · Coalition table for active sample + selected feature ───────────────
#%%

rows = coalition_rows(x_act, COALITION_FEATURE)
shap_check = sum(r["weight"] * r["marginal"] for r in rows) * T

print(f"\nCoalition table — '{FEATURES[COALITION_FEATURE]}' | {ACTIVE_SAMPLE}")
print(f"{'Coalition':<36} {'w/o':>7} {'w/':>7} {'marginal':>10}  weight")
print("-" * 68)
for r in rows:
    print(
        f"  {r['coalition']:<34}"
        f"  {r['pred_without']*T:>6.0f}K"
        f"  {r['pred_with']*T:>6.0f}K"
        f"  {r['marginal']*T:>+9.1f}K"
        f"  {r['weight']:.4f}"
    )
print("-" * 68)
print(f"  SHAP (weighted avg): {shap_check:+.1f}K"
      f"  (direct: {sv_act[COALITION_FEATURE]*T:+.1f}K)  ✓")

marginals = np.array([r["marginal"] * T for r in rows])
print(f"  Range: {marginals.min():+.0f}K to {marginals.max():+.0f}K"
      f"  ({marginals.max()-marginals.min():.0f}K spread)")
if marginals.min() < 0 < marginals.max():
    print(f"  *** SIGN REVERSAL: marginal changes sign across coalitions! ***")

# Bar chart of marginals
fig2, ax2 = plt.subplots(figsize=(8, 5))
y_pos = np.arange(len(rows))
colors = [BLUE if m >= 0 else RED for m in marginals]

ax2.barh(y_pos, marginals, color=colors, alpha=0.85, height=0.6)
ax2.axvline(0, color="#555", lw=0.8)
ax2.axvline(shap_check, color="#222", lw=1.5, linestyle="--",
            label=f"SHAP = {shap_check:+.0f}K (weighted avg)")

labels = [r["coalition"] + f"   w={r['weight']:.3f}" for r in rows]
ax2.set_yticks(y_pos)
ax2.set_yticklabels(labels, fontsize=8)
ax2.set_xlabel(f"Marginal contribution of {FEATURES[COALITION_FEATURE]} ($K)")
ax2.set_title(
    f"Coalition Table: {FEATURES[COALITION_FEATURE]} — {ACTIVE_SAMPLE}\n"
    f"(range {marginals.min():+.0f}K to {marginals.max():+.0f}K)",
    fontsize=10
)
ax2.legend(fontsize=9)
fig2.tight_layout()
fig2.savefig(PLOT_DIR / "shapley_coalition_table.png", dpi=150)
plt.show()
print("Saved shapley_coalition_table.png")

# ── 7 · Side-by-side SHAP (active sample) vs model importance
#%%
# Left: signed SHAP bars for the active sample (green = positive, red = negative)
# Right: model.feature_importances_ bars (always positive, never changes)
# Both sorted by |SHAP| of the active sample so features align row-for-row.

sv_act_k = sv_act * T   # convert from $100K to $K
order4 = np.argsort(np.abs(sv_act_k))[::-1]   # sort by |SHAP| descending
feat_labels_sorted = [FEATURES[i] for i in order4]
shap_sorted  = sv_act_k[order4]                            # $K
fi_sorted    = model.feature_importances_[order4] * 100    # %

y_pos = np.arange(N)

fig4, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(10, 3.5), sharey=True)
fig4.subplots_adjust(wspace=0.05)

# --- Left: signed SHAP ---
bar_colors = [BLUE if v >= 0 else RED for v in shap_sorted]
ax_l.barh(y_pos, shap_sorted, color=bar_colors, alpha=0.85, height=0.55)
ax_l.axvline(0, color="#555", lw=0.8)
for yi, val in zip(y_pos, shap_sorted):
    ha = "left" if val >= 0 else "right"
    pad = 2 if val >= 0 else -2
    ax_l.text(val + pad, yi, f"{val:+.0f}K", va="center", ha=ha, fontsize=8.5)
ax_l.set_yticks(y_pos)
ax_l.set_yticklabels(feat_labels_sorted, fontsize=10)
ax_l.set_xlabel("SHAP value ($K)", fontsize=9)
ax_l.set_title(f"This house: {ACTIVE_SAMPLE}", fontsize=10)
ax_l.invert_yaxis()
lim = max(abs(shap_sorted)) * 1.35
ax_l.set_xlim(-lim, lim)

# --- Right: model feature_importances_ ---
ax_r.barh(y_pos, fi_sorted, color="#888", alpha=0.75, height=0.55)
for yi, val in zip(y_pos, fi_sorted):
    ax_r.text(val + 0.5, yi, f"{val:.1f}%", va="center", ha="left", fontsize=8.5)
ax_r.set_xlabel("Model feature importance (%)", fontsize=9)
ax_r.set_title("Global model (fixed)", fontsize=10)
ax_r.set_xlim(0, max(fi_sorted) * 1.4)
# sharey=True: ax_l.invert_yaxis() already inverted both axes — do NOT call again here

fig4.suptitle(
    "Left updates per house  ·  Right is always fixed",
    fontsize=9, color="#555", y=1.01
)
fig4.tight_layout()
fig4.savefig(PLOT_DIR / "shapley_comparison.png", dpi=150)
plt.show()
print("Saved shapley_comparison.png")

# Print ranking table for all 4 samples
print("\nFeature ranking per sample vs global model importance:")
print(f"  {'Feature':<12}", end="")
for name in SAMPLES:
    print(f"  {name[:12]:<12}", end="")
print("  Global(fi)")
abs_shaps_all = np.array([np.abs(all_shap[n]) * T for n in SAMPLES])
for i in range(N):
    print(f"  {FEATURES[i]:<12}", end="")
    for k in range(len(SAMPLES)):
        rank = int(N - np.argsort(np.argsort(abs_shaps_all[k]))[i])
        print(f"  #{rank:<11}", end="")
    rank_g = int(N - np.argsort(np.argsort(model.feature_importances_))[i])
    print(f"  #{rank_g}")


# ── 8 · Summary panel: global importance + signed SHAP distribution ────────
#%%
# Broader sample for a distribution view (each sample costs 2**N model predicts)
rng_summary = np.random.default_rng(1)
SUMMARY_N = 200
summary_idx = rng_summary.choice(len(X_test), size=SUMMARY_N, replace=False)
X_summary = X_test[summary_idx]

shap_summary = np.array([shap_values(x) for x in X_summary]) * T   # ($K), shape (SUMMARY_N, N)
mean_abs_shap = np.abs(shap_summary).mean(axis=0)
order_summary = np.argsort(mean_abs_shap)[::-1]
feat_labels_summary = [FEATURES[i] for i in order_summary]
print(f"\nMean |SHAP| ranking (n={SUMMARY_N}): "
      + ", ".join(f"{FEATURES[i]}={mean_abs_shap[i]:.1f}K" for i in order_summary))

fig5, (ax5l, ax5r) = plt.subplots(
    1, 2, figsize=(11, 4.5), sharey=True, gridspec_kw={"width_ratios": [1, 2]}
)
fig5.subplots_adjust(wspace=0.08)

# --- (a) Global feature importance: mean |SHAP| over the summary sample ---
y_pos5 = np.arange(N)
ax5l.barh(y_pos5, mean_abs_shap[order_summary], color="#888", alpha=0.8, height=0.6)
for yi, val in zip(y_pos5, mean_abs_shap[order_summary]):
    ax5l.text(val + 0.4, yi, f"{val:.1f}K", va="center", fontsize=8.5)
ax5l.set_yticks(y_pos5)
ax5l.set_yticklabels(feat_labels_summary, fontsize=10)
ax5l.invert_yaxis()
ax5l.set_xlabel("Mean |SHAP value| ($K)", fontsize=9)
ax5l.set_title("Global feature importance", fontsize=10)

# --- (b) Signed SHAP distribution (beeswarm; color = that sample's feature value) ---
cmap = plt.cm.coolwarm
rng_jitter = np.random.default_rng(2)
for row, fi in enumerate(order_summary):
    vals = shap_summary[:, fi]
    fvals = X_summary[:, fi]
    fnorm = (fvals - fvals.min()) / (fvals.max() - fvals.min() + 1e-12)
    jitter = rng_jitter.uniform(-0.35, 0.35, size=len(vals))
    ax5r.scatter(vals, row + jitter, c=fnorm, cmap=cmap, s=14, alpha=0.75, linewidths=0)
    
ax5r.axvline(0, color="#555", lw=0.8)
ax5r.set_xlabel("SHAP value: price move ($K)", fontsize=9)
ax5r.set_title(f"Signed SHAP distribution  (n={SUMMARY_N} test samples)", fontsize=10)
# sharey=True: ax5l.invert_yaxis() already inverted both axes — do NOT call again here

sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, 1))
sm.set_array([])
cbar = fig5.colorbar(sm, ax=ax5r, fraction=0.05, pad=0.02)
cbar.set_label("Feature value", fontsize=8)
cbar.set_ticks([0, 1])
cbar.set_ticklabels(["low", "high"])

fig5.tight_layout(rect=(0, 0, 1, 0.94))
fig5.savefig(PLOT_DIR / "shapley_summary.png", dpi=150)
plt.show()
print("Saved shapley_summary.png")
