"""
EDA — Wheat Seeds (UCI Seeds)

Three focused plots that motivate the classification game:
  1. Class distribution: three balanced wheat varieties
  2. Feature separability: ANOVA F-scores for each geometric feature
  3. Top-3 feature distributions by variety (box plots)

These plots are the basis for the in-browser EDA panel shown before the game.

Run from repo root:
  .venv/Scripts/python offline/explore/eda_seeds.py
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import f_oneway

# ── Paths ─────────────────────────────────────────────────────────────────────

REPO_ROOT = Path(__file__).parent.parent.parent
CSV_FILE  = REPO_ROOT / "data" / "Seed_Data.csv"
PLOT_DIR  = Path(__file__).parent / "plots" / "eda_seeds"
PLOT_DIR.mkdir(parents=True, exist_ok=True)

# ── Colors (match project palette) ────────────────────────────────────────────

CLR_KAMA     = "#00662c"
CLR_ROSA     = "#e05c3a"
CLR_CANADIAN = "#aec6e8"
COLORS       = {"Kama": CLR_KAMA, "Rosa": CLR_ROSA, "Canadian": CLR_CANADIAN}

# ── Class names (target: 0=Kama, 1=Rosa, 2=Canadian) ─────────────────────────

CLASS_MAP = {0: "Kama", 1: "Rosa", 2: "Canadian"}

# ─────────────────────────────────────────────────────────────────────────────
#%% Load & label
# ─────────────────────────────────────────────────────────────────────────────

df = pd.read_csv(CSV_FILE)
df["variety"] = df["target"].map(CLASS_MAP)

feat_cols   = [c for c in df.columns if c not in ("target", "variety")]
feat_labels = {
    "A":     "Area",
    "P":     "Perimeter",
    "C":     "Compactness",
    "LK":    "Kernel length",
    "WK":    "Kernel width",
    "A_Coef": "Asymmetry coeff.",
    "LKG":   "Groove length",
}
n_total      = len(df)
class_order  = list(CLASS_MAP.values())   # Kama, Rosa, Canadian
class_counts = {cls: (df["variety"] == cls).sum() for cls in class_order}

print(f"Seeds dataset: {n_total} wheat kernels, {len(feat_cols)} geometric features")
print("Class distribution:")
for cls, cnt in class_counts.items():
    print(f"  {cls:<10s}  {cnt:3d} ({cnt/n_total:.1%})")
is_balanced = len(set(class_counts.values())) == 1
print(f"  → {'perfectly balanced' if is_balanced else 'imbalanced'}")
print()

# ANOVA F-statistics: how well does each feature separate the 3 classes?
f_scores: dict[str, float] = {}
for feat in feat_cols:
    groups = [df[df["variety"] == cls][feat].values for cls in class_order]
    f_val, _ = f_oneway(*groups)
    f_scores[feat] = float(f_val)

f_series = pd.Series(f_scores).sort_values(ascending=False)
top3      = list(f_series.index[:3])

print("ANOVA F-statistic per feature (higher = better class separation):")
for feat, f in f_series.items():
    print(f"  {feat:<8s}  F={f:7.1f}")
print()

print("Class-conditional means for top 3 features:")
for feat in top3:
    means = {cls: df[df["variety"] == cls][feat].mean() for cls in class_order}
    print(f"  {feat}: " + ", ".join(f"{cls}={v:.3f}" for cls, v in means.items()))

# ─────────────────────────────────────────────────────────────────────────────
#%% Plot 1: Class distribution
# ─────────────────────────────────────────────────────────────────────────────

counts_list = [class_counts[cls] for cls in class_order]

fig, ax = plt.subplots(figsize=(6, 4))
bars = ax.bar(
    class_order,
    counts_list,
    color=[COLORS[cls] for cls in class_order],
    edgecolor="white", linewidth=1.2, width=0.5,
)

for bar, cnt in zip(bars, counts_list):
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 1,
        str(cnt), ha="center", va="bottom", fontsize=10,
    )

ax.set_ylabel("Number of kernels")
ax.set_ylim(0, 85)
ax.set_title(
    "Three wheat varieties — each with exactly 70 kernels (balanced)",
    fontsize=11, fontweight="bold",
)
ax.spines[["top", "right"]].set_visible(False)
ax.grid(axis="y", linestyle="--", alpha=0.4)
fig.tight_layout()

out = PLOT_DIR / "eda_seeds_class_distribution.png"
fig.savefig(out, dpi=150, bbox_inches="tight")
print(f"\nSaved: {out.name}")
plt.show()

# ─────────────────────────────────────────────────────────────────────────────
#%% Plot 2: Feature separability (ANOVA F-scores)
# ─────────────────────────────────────────────────────────────────────────────

ordered     = f_series.sort_values(ascending=True)
bar_colors  = [CLR_KAMA if feat == f_series.index[0] else "#aec6e8" for feat in ordered.index]
label_names = [feat_labels.get(feat, feat) for feat in ordered.index]

fig, ax = plt.subplots(figsize=(7, 4))
ax.barh(label_names, ordered.values, color=bar_colors, edgecolor="white")

for i, (feat, f) in enumerate(ordered.items()):
    ax.text(f + 8, i, f"{f:.0f}", va="center", fontsize=8.5)

ax.set_xlabel("ANOVA F-statistic (higher = better separation across varieties)")
ax.set_title(
    f"{feat_labels.get(f_series.index[0], f_series.index[0])} is the strongest single separator",
    fontsize=11, fontweight="bold",
)
ax.spines[["top", "right"]].set_visible(False)
ax.grid(axis="x", linestyle="--", alpha=0.4)
fig.tight_layout()

out = PLOT_DIR / "eda_seeds_feature_separability.png"
fig.savefig(out, dpi=150, bbox_inches="tight")
print(f"Saved: {out.name}")
plt.show()

# ─────────────────────────────────────────────────────────────────────────────
#%% Plot 3: Top-3 feature distributions by variety (box plots)
# ─────────────────────────────────────────────────────────────────────────────

fig, axes = plt.subplots(1, 3, figsize=(11, 4.5))

for ax, feat in zip(axes, top3):
    groups = [df[df["variety"] == cls][feat].values for cls in class_order]

    bp = ax.boxplot(
        groups,
        tick_labels=class_order,
        patch_artist=True,
        widths=0.45,
        showfliers=True,
        flierprops={"marker": ".", "markersize": 3, "alpha": 0.3},
    )
    for box, cls in zip(bp["boxes"], class_order):
        box.set_facecolor(COLORS[cls])
        box.set_alpha(0.8)
    for median in bp["medians"]:
        median.set(color="black", linewidth=1.5)

    ax.set_title(feat_labels.get(feat, feat), fontsize=10, fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", linestyle="--", alpha=0.4)

fig.suptitle(
    "Varieties overlap just enough that a clean model lands ~88–95% — not trivial",
    fontsize=11, fontweight="bold", y=1.01,
)
fig.tight_layout()

out = PLOT_DIR / "eda_seeds_feature_by_variety.png"
fig.savefig(out, dpi=150, bbox_inches="tight")
print(f"Saved: {out.name}")
plt.show()

print("\n=== Summary for frontend EDA panel ===")
print(f"Dataset: {n_total} wheat kernels | {len(feat_cols)} geometric features")
for cls, cnt in class_counts.items():
    print(f"  {cls:<10s}: {cnt} kernels ({cnt/n_total:.1%})")
print(f"Class balance: {'equal (70/70/70)' if is_balanced else 'unequal'} — accuracy is a valid primary metric")
best_feat = f_series.index[0]
print(f"Best single predictor: {best_feat} / {feat_labels.get(best_feat, best_feat)} (ANOVA F={f_series.iloc[0]:.0f})")
print(f"Key challenge: varieties overlap in feature space — simple rules fall short at ~88-95% ceiling")
