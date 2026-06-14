"""
EDA — Wine Quality (red, Kaggle WineQT)

Three focused plots that motivate the classification game:
  1. Raw quality score distribution with binary-split threshold
  2. Feature correlations with quality  (which chemistry signals matter?)
  3. Top-3 feature distributions by class (separation vs. noise)

These plots are the basis for the in-browser EDA panel shown before the game.

Run from repo root:
  .venv/Scripts/python offline/explore/eda_wine.py
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ── Paths ─────────────────────────────────────────────────────────────────────

REPO_ROOT = Path(__file__).parent.parent.parent
CSV_FILE  = REPO_ROOT / "data" / "WineQT.csv"
PLOT_DIR  = Path(__file__).parent / "plots" / "eda_wine"
PLOT_DIR.mkdir(parents=True, exist_ok=True)

# ── Colors (match project palette) ────────────────────────────────────────────

CLR_GOOD     = "#00662c"
CLR_NOT_GOOD = "#aec6e8"
CLR_BASELINE = "#e05c3a"
CLR_NEUTRAL  = "#aec6e8"

# ─────────────────────────────────────────────────────────────────────────────
#%% Load & label
# ─────────────────────────────────────────────────────────────────────────────

df = pd.read_csv(CSV_FILE)
df["label"] = df["quality"].apply(lambda q: "good" if q >= 7 else "not_good")

feat_cols = [c for c in df.columns if c not in ("quality", "Id", "label")]
n_total   = len(df)
n_good    = (df["label"] == "good").sum()
n_not     = n_total - n_good

print(f"Wine dataset: {n_total} wines, {len(feat_cols)} features")
print(f"Binary split at quality ≥ 7:")
print(f"  good:     {n_good:4d} ({n_good/n_total:.1%})")
print(f"  not_good: {n_not:4d} ({n_not/n_total:.1%})")
print(f"  majority-class baseline accuracy: {n_not/n_total:.1%}")
print()

# Feature correlations with quality (absolute)
corrs = df[feat_cols].corrwith(df["quality"]).abs().sort_values(ascending=False)
print("Feature correlations with quality (|r|):")
for feat, r in corrs.items():
    print(f"  {feat:<25s}  {r:.3f}")
print()

# Class-conditional means for top features
top3 = list(corrs.index[:3])
print("Class-conditional stats for top 3 features:")
for feat in top3:
    g  = df[df["label"] == "good"][feat]
    ng = df[df["label"] == "not_good"][feat]
    print(f"  {feat}: good median={g.median():.2f}, not_good median={ng.median():.2f}")

# ─────────────────────────────────────────────────────────────────────────────
#%% Plot 1: Quality score distribution with split threshold
# ─────────────────────────────────────────────────────────────────────────────

quality_counts = df["quality"].value_counts().sort_index()
colors_hist = [CLR_GOOD if q >= 7 else CLR_NEUTRAL for q in quality_counts.index]

fig, ax = plt.subplots(figsize=(7, 4))
bars = ax.bar(quality_counts.index, quality_counts.values, color=colors_hist,
              edgecolor="white", linewidth=1.2, width=0.7)

for bar, (q, cnt) in zip(bars, quality_counts.items()):
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 8,
        str(cnt), ha="center", va="bottom", fontsize=9,
    )

ax.axvline(6.5, color=CLR_BASELINE, linestyle="--", linewidth=1.8,
           label='Binary threshold: quality ≥ 7 → "good"')
ax.set_xlabel("Wine quality score (human tasting panel)")
ax.set_ylabel("Number of wines")
ax.set_xticks(quality_counts.index)
ax.set_title(
    f"Only {n_good/n_total:.0%} of wines score ≥ 7 — strong class imbalance",
    fontsize=11, fontweight="bold",
)
ax.legend(fontsize=9)
ax.spines[["top", "right"]].set_visible(False)
ax.grid(axis="y", linestyle="--", alpha=0.4)
fig.tight_layout()

out = PLOT_DIR / "eda_wine_quality_distribution.png"
fig.savefig(out, dpi=150, bbox_inches="tight")
print(f"\nSaved: {out.name}")
plt.show()

# ─────────────────────────────────────────────────────────────────────────────
#%% Plot 2: Feature correlation ranking
# ─────────────────────────────────────────────────────────────────────────────

ordered = corrs.sort_values(ascending=True)   # ascending → strongest at top
bar_colors = [CLR_GOOD if f == corrs.index[0] else CLR_NEUTRAL for f in ordered.index]

fig, ax = plt.subplots(figsize=(7, 5))
ax.barh(ordered.index, ordered.values, color=bar_colors, edgecolor="white")

for i, (feat, r) in enumerate(ordered.items()):
    ax.text(r + 0.008, i, f"{r:.2f}", va="center", fontsize=8.5)

ax.set_xlabel("|Pearson r| with quality score")
ax.set_xlim(0, 0.60)
ax.set_title(
    "Alcohol content is the strongest single predictor of quality",
    fontsize=11, fontweight="bold",
)
ax.spines[["top", "right"]].set_visible(False)
ax.grid(axis="x", linestyle="--", alpha=0.4)
fig.tight_layout()

out = PLOT_DIR / "eda_wine_feature_correlations.png"
fig.savefig(out, dpi=150, bbox_inches="tight")
print(f"Saved: {out.name}")
plt.show()

# ─────────────────────────────────────────────────────────────────────────────
#%% Plot 3: Top-3 feature distributions by class (box plots)
# ─────────────────────────────────────────────────────────────────────────────

fig, axes = plt.subplots(1, 3, figsize=(11, 4.5))

for ax, feat in zip(axes, top3):
    data_good = df[df["label"] == "good"][feat].values
    data_not  = df[df["label"] == "not_good"][feat].values

    bp = ax.boxplot(
        [data_good, data_not],
        tick_labels=["good", "not_good"],
        patch_artist=True,
        widths=0.45,
        showfliers=True,
        flierprops={"marker": ".", "markersize": 3, "alpha": 0.3},
    )
    bp["boxes"][0].set_facecolor(CLR_GOOD)
    bp["boxes"][0].set_alpha(0.7)
    bp["boxes"][1].set_facecolor(CLR_NEUTRAL)
    bp["boxes"][1].set_alpha(0.7)
    for median in bp["medians"]:
        median.set(color="black", linewidth=1.5)

    ax.set_title(feat, fontsize=10, fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", linestyle="--", alpha=0.4)

fig.suptitle(
    "Top features show class separation — but overlap means the task is hard",
    fontsize=11, fontweight="bold", y=1.01,
)
fig.tight_layout()

out = PLOT_DIR / "eda_wine_feature_by_class.png"
fig.savefig(out, dpi=150, bbox_inches="tight")
print(f"Saved: {out.name}")
plt.show()

print("\n=== Summary for frontend EDA panel ===")
print(f"Dataset: {n_total} red wines | {len(feat_cols)} physicochemical features")
print(f"Positive class: 'good' (quality ≥ 7) — {n_good} wines ({n_good/n_total:.1%})")
print(f"Majority baseline accuracy: {n_not/n_total:.1%} (predict 'not_good' for all)")
print(f"Best single predictor: alcohol (|r| = {corrs['alcohol']:.2f})")
print(f"Key challenge: noisy human labels → irreducible error even for powerful models")
