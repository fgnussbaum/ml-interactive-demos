"""
EDA — Thyroid Screening (thyroid-ann, UCI / OpenML)

Three focused plots that motivate the classification game:
  1. Class distribution (extreme imbalance: 92.5 % healthy)
  2. Feature separability ranking — which features help after V17 (TSH) removed?
  3. Class-conditional means for the most-differentiating features

Note on feature names: the dataset uses anonymous labels V1-V21.  The game
drops V17 to prevent a trivial single-feature solution.  V18-V21 appear to be
continuous lab values; V1-V16 are binary medical flags.

These plots are the basis for the in-browser EDA panel shown before the game.

Run from repo root:
  .venv/Scripts/python offline/explore/eda_thyroid.py
"""
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd

# ── Add repo root to path so game.datasets is importable ─────────────────────

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from game.datasets import load_dataset
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import f1_score

# ── Paths ─────────────────────────────────────────────────────────────────────

PLOT_DIR = Path(__file__).parent / "plots" / "eda_thyroid"
PLOT_DIR.mkdir(parents=True, exist_ok=True)

# ── Colors (match project palette) ────────────────────────────────────────────

CLR_SICK     = "#e05c3a"
CLR_NORMAL   = "#aec6e8"
CLR_BASELINE = "#e05c3a"
CLR_TOP      = "#00662c"

# ─────────────────────────────────────────────────────────────────────────────
#%% Load data via game.datasets (V17 already dropped)
# ─────────────────────────────────────────────────────────────────────────────

ds = load_dataset("thyroid", seed=42)
X  = np.vstack([ds.X_train, ds.X_test])
y  = np.concatenate([ds.y_train, ds.y_test])

n_total   = len(y)
cls_names = ds.class_names                    # ['sick', 'normal']
counts    = np.array([(y == i).sum() for i in range(len(cls_names))])
props     = counts / n_total

healthy_idx   = cls_names.index("normal")
sick_idx     = cls_names.index("sick")
majority_prop = props[healthy_idx]

print(f"Thyroid dataset (V17 removed): {n_total} patients, {X.shape[1]} features")
print(f"Classes: {cls_names}")
for name, cnt, prop in zip(cls_names, counts, props):
    print(f"  {name}: {cnt} ({prop:.1%})")
print(f"Majority-class baseline accuracy: {majority_prop:.1%}")
print(f"  → a model that always predicts 'healthy' catches 0 % of sick patients")

# ─────────────────────────────────────────────────────────────────────────────
#%% Feature separability (single depth-1 tree per feature, CV macro-F1)
# ─────────────────────────────────────────────────────────────────────────────

print("\nComputing single-feature separability scores (5-fold CV) …")
CV_FOLDS = 5
cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=42)

sep_scores: dict[str, float] = {}
for j, name in enumerate(ds.feature_names):
    y_pred = cross_val_predict(
        DecisionTreeClassifier(max_depth=1, random_state=42),
        X[:, [j]], y, cv=cv,
    )
    sep_scores[name] = f1_score(y, y_pred, average="macro", zero_division=0)

sep = pd.Series(sep_scores).sort_values(ascending=False)

print("Top features (single-split macro-F1):")
print(sep.head(8).round(3).to_string())

# ─────────────────────────────────────────────────────────────────────────────
#%% Class-conditional means for features that differ most between classes
# ─────────────────────────────────────────────────────────────────────────────

df_feat = pd.DataFrame(X, columns=ds.feature_names)
df_feat["class"] = [cls_names[yi] for yi in y]

mean_diff = (
    df_feat.groupby("class")[ds.feature_names].mean()
    .diff().iloc[-1].abs()         # |mean_healthy - mean_sick|
    .sort_values(ascending=False)
)
top_diff_features = list(mean_diff.index[:6])

print("\nFeatures with largest class-conditional mean difference:")
for feat in top_diff_features:
    mn = df_feat[df_feat["class"] == "normal"][feat].mean()
    ma = df_feat[df_feat["class"] == "sick"][feat].mean()
    print(f"  {feat}: healthy={mn:.3f}, sick={ma:.3f}  Δ={abs(mn-ma):.3f}")

# ─────────────────────────────────────────────────────────────────────────────
#%% Plot 1: Class distribution
# ─────────────────────────────────────────────────────────────────────────────

colors_cls = [CLR_SICK if c == "sick" else CLR_NORMAL for c in cls_names]

fig, ax = plt.subplots(figsize=(5.5, 4))
bars = ax.bar(cls_names, props, color=colors_cls, edgecolor="white", linewidth=1.2, width=0.5)

for bar, prop in zip(bars, props):
    ax.text(
        bar.get_x() + bar.get_width() / 2, prop + 0.01,
        f"{prop:.1%}", ha="center", va="bottom", fontsize=11, fontweight="bold",
    )

ax.axhline(
    majority_prop, color=CLR_BASELINE, linestyle="--", linewidth=1.8,
    label=f"Majority-class baseline accuracy ({majority_prop:.1%})",
)
ax.set_ylabel("Proportion of patients")
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
ax.set_title(
    "92 % of patients are healthy — accuracy alone is deceiving",
    fontsize=11, fontweight="bold",
)
ax.legend(fontsize=9)
ax.spines[["top", "right"]].set_visible(False)
ax.grid(axis="y", linestyle="--", alpha=0.4)
fig.tight_layout()

out = PLOT_DIR / "eda_thyroid_class_distribution.png"
fig.savefig(out, dpi=150, bbox_inches="tight")
print(f"\nSaved: {out.name}")
plt.show()

# ─────────────────────────────────────────────────────────────────────────────
#%% Plot 2: Feature separability ranking (top 12 after V17 removed)
# ─────────────────────────────────────────────────────────────────────────────

top_n  = 12
top_sep = sep.head(top_n).sort_values(ascending=True)   # ascending → strongest on top
bar_colors = [CLR_TOP if f == sep.index[0] else CLR_NORMAL for f in top_sep.index]

fig, ax = plt.subplots(figsize=(7, 5))
ax.barh(top_sep.index, top_sep.values, color=bar_colors, edgecolor="white")

for i, (feat, sc) in enumerate(top_sep.items()):
    ax.text(sc + 0.008, i, f"{sc:.2f}", va="center", fontsize=8.5)

ax.set_xlabel("Best single-split macro F1 (5-fold CV)")
ax.set_xlim(0, 0.85)
ax.axvline(0.5, color="gray", linestyle=":", linewidth=1,
           label="coin-flip baseline (0.50)")
ax.set_title(
    f"Top {top_n} features (V17 removed) — task is harder, still solvable",
    fontsize=11, fontweight="bold",
)
ax.legend(fontsize=9)
ax.spines[["top", "right"]].set_visible(False)
ax.grid(axis="x", linestyle="--", alpha=0.4)
fig.tight_layout()

out = PLOT_DIR / "eda_thyroid_feature_separability.png"
fig.savefig(out, dpi=150, bbox_inches="tight")
print(f"Saved: {out.name}")
plt.show()

# ─────────────────────────────────────────────────────────────────────────────
#%% Plot 3: Class-conditional means for top differentiating features
#
#  Grouped bar chart: for each feature in top_diff_features, show mean value
#  for healthy vs. sick side by side.  Features with means near 0/1 are
#  binary flags; others are continuous lab values.
# ─────────────────────────────────────────────────────────────────────────────

show_feats = top_diff_features[:6]
x = np.arange(len(show_feats))
width = 0.35

means_healthy   = [df_feat[df_feat["class"] == "normal"][f].mean()   for f in show_feats]
means_sick = [df_feat[df_feat["class"] == "sick"][f].mean() for f in show_feats]

fig, ax = plt.subplots(figsize=(9, 4.5))
b1 = ax.bar(x - width / 2, means_healthy,   width, label="healthy",  color=CLR_NORMAL,   edgecolor="white")
b2 = ax.bar(x + width / 2, means_sick, width, label="sick", color=CLR_SICK, edgecolor="white")

ax.set_xticks(x)
ax.set_xticklabels(show_feats)
ax.set_ylabel("Mean feature value")
ax.set_title(
    "Features differ between healthy and sick patients",
    fontsize=11, fontweight="bold",
)
ax.legend(fontsize=9)
ax.spines[["top", "right"]].set_visible(False)
ax.grid(axis="y", linestyle="--", alpha=0.4)
fig.tight_layout()

out = PLOT_DIR / "eda_thyroid_class_means.png"
fig.savefig(out, dpi=150, bbox_inches="tight")
print(f"Saved: {out.name}")
plt.show()

print("\n=== Summary for frontend EDA panel ===")
print(f"Dataset: {n_total} patients | {X.shape[1]} features (V17 removed)")
print(f"Sick: {counts[sick_idx]} ({props[sick_idx]:.1%})")
print(f"Healthy: {counts[healthy_idx]} ({props[healthy_idx]:.1%})")
print(f"Majority baseline accuracy: {majority_prop:.1%} — but it catches 0 % of sick patients")
print(f"Best single-feature macro-F1: {sep.iloc[0]:.1%} ({sep.index[0]})")
print(f"Key challenge: extreme imbalance — cost metric needed to measure real value")
