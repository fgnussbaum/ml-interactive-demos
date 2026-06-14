"""
Research question: What distinguishes individual trees within a random forest on Palmer Penguins?
Explores per-tree properties (leaf count, depth, feature diversity, OOB accuracy, disagreement)
and tries several 2D layouts to find the most visually distinctive panel for the RF demo slot.
"""

# %%
""" [1] Imports & config """
from __future__ import annotations

from pathlib import Path

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier

PLOT_DIR = Path(__file__).parent / "plots" / "penguins_trees"
PLOT_DIR.mkdir(parents=True, exist_ok=True)

FEATURES   = ['bill_length_mm', 'bill_depth_mm', 'flipper_length_mm', 'body_mass_g']
N_TREES    = 100
TREE_GREEN = '#2e8b57'

print(f"Output dir: {PLOT_DIR}")

# %%
""" [2] Load & prepare data
333 rows (344 raw − 11 with any NA).
"""
df = sns.load_dataset('penguins').dropna()
X  = df[FEATURES].values
y  = df['species'].map({'Adelie': 0, 'Chinstrap': 1, 'Gentoo': 2}).values.astype(int)
print(f"Samples: {len(X)}, features: {len(FEATURES)}, classes: 3")

# %%
""" [3] Train random forest
oob_score=True so sklearn tracks bootstrap indices via estimators_samples_.
"""
rf = RandomForestClassifier(n_estimators=N_TREES, oob_score=True, random_state=42)
rf.fit(X, y)
print(f"Train accuracy : {rf.score(X, y):.4f}")
print(f"OOB score      : {rf.oob_score_:.4f}")

# %%
""" [4] Per-tree stats
For each of the N_TREES estimators: leaf count, max depth, unique features used,
per-tree OOB accuracy, and disagreement rate with the full forest's majority vote.
"""
forest_preds  = rf.predict(X)
n_samples     = len(X)

n_leaves_arr  = np.empty(N_TREES, dtype=int)
max_depth_arr = np.empty(N_TREES, dtype=int)
n_feat_arr    = np.empty(N_TREES, dtype=int)
oob_acc_arr   = np.empty(N_TREES)
disagree_arr  = np.empty(N_TREES)

for i, (est, boot_idx) in enumerate(zip(rf.estimators_, rf.estimators_samples_)):
    t = est.tree_
    n_leaves_arr[i]  = t.n_leaves
    max_depth_arr[i] = t.max_depth
    n_feat_arr[i]    = len({int(f) for f in t.feature if f >= 0})

    oob_mask = np.ones(n_samples, dtype=bool)
    oob_mask[np.unique(boot_idx)] = False
    oob_acc_arr[i] = est.score(X[oob_mask], y[oob_mask]) if oob_mask.sum() > 0 else np.nan

    disagree_arr[i] = (est.predict(X) != forest_preds).mean()

for label, arr in [
    ('n_leaves',   n_leaves_arr),
    ('max_depth',  max_depth_arr),
    ('n_features', n_feat_arr),
    ('oob_acc',    oob_acc_arr),
    ('disagree %', disagree_arr * 100),
]:
    print(f"  {label:11s}  mean={np.nanmean(arr):6.2f}  "
          f"[{np.nanmin(arr):.2f} – {np.nanmax(arr):.2f}]")

# %%
""" [5] Helper: map leaf counts to scatter point area """
def leaf_sizes(arr: np.ndarray, lo: float = 18, hi: float = 260) -> np.ndarray:
    """Normalize leaf count array to matplotlib point-area range [lo, hi]."""
    mn, mx = arr.min(), arr.max()
    return lo + (arr - mn) / max(mx - mn, 1e-9) * (hi - lo)

SIZES = leaf_sizes(n_leaves_arr)
rng   = np.random.default_rng(0)

# %%
""" [6] Plot A — leaves vs OOB accuracy
Shows how individual tree quality varies; dashed line = overall OOB baseline.
"""
fig, ax = plt.subplots(figsize=(7, 4.5))
ax.scatter(n_leaves_arr, oob_acc_arr, s=SIZES, color=TREE_GREEN,
           alpha=0.55, edgecolors='white', linewidths=0.5)
ax.axhline(rf.oob_score_, color='#444', lw=1.2, ls='--',
           label=f'Overall OOB  {rf.oob_score_:.3f}')
ax.set_xlabel('Leaf count')
ax.set_ylabel('Per-tree OOB accuracy')
ax.set_title('Each dot = one tree  ·  size = leaf count')
ax.legend(fontsize=9)
fig.tight_layout()
fig.savefig(PLOT_DIR / 'penguins_trees_leaves_oob.png', dpi=110)
plt.show()
print("Saved: penguins_trees_leaves_oob.png")

# %%
""" [7] Plot B — leaves vs unique features used (discrete, 1-4)
Captures the 'random' in random forest: each tree only sees a subset of features per split.
Jitter added to y so dots don't stack.
"""
jy = rng.uniform(-0.14, 0.14, N_TREES)
fig, ax = plt.subplots(figsize=(7, 4.5))
ax.scatter(n_leaves_arr, n_feat_arr + jy, s=SIZES, color=TREE_GREEN,
           alpha=0.55, edgecolors='white', linewidths=0.5)
ax.set_xlabel('Leaf count')
ax.set_ylabel('Distinct features used')
ax.set_yticks([1, 2, 3, 4])
ax.set_title('Each dot = one tree  ·  size = leaf count')
fig.tight_layout()
fig.savefig(PLOT_DIR / 'penguins_trees_leaves_features.png', dpi=110)
plt.show()
print("Saved: penguins_trees_leaves_features.png")

# %%
""" [8] Plot C — leaves vs disagreement rate
How often does each tree contradict the forest's majority vote?
Simpler (shallower, fewer leaves) trees tend to disagree more.
"""
fig, ax = plt.subplots(figsize=(7, 4.5))
ax.scatter(n_leaves_arr, disagree_arr * 100, s=SIZES, color=TREE_GREEN,
           alpha=0.55, edgecolors='white', linewidths=0.5)
ax.set_xlabel('Leaf count')
ax.set_ylabel('Disagreement with forest (%)')
ax.set_title('Each dot = one tree  ·  size = leaf count')
fig.tight_layout()
fig.savefig(PLOT_DIR / 'penguins_trees_leaves_disagree.png', dpi=110)
plt.show()
print("Saved: penguins_trees_leaves_disagree.png")

# %%
""" [9] Plot D — 'forest grid': 10 × 10 spatial layout  ← most visually distinctive
Trees arranged on a grid, sorted best-to-worst OOB accuracy.
Color encodes OOB accuracy (dark green = accurate), size encodes leaf count.
Micro-jitter within each cell gives an organic 'planted' feel.
"""
order  = np.argsort(oob_acc_arr)[::-1]   # best first → top-left
cols   = (np.arange(N_TREES) % 10).astype(float)
rows   = (np.arange(N_TREES) // 10).astype(float)
rng2   = np.random.default_rng(7)
x_pos  = cols[order] + rng2.uniform(-0.22, 0.22, N_TREES)
y_pos  = rows[order] + rng2.uniform(-0.18, 0.18, N_TREES)

norm   = mcolors.Normalize(vmin=oob_acc_arr.min(), vmax=oob_acc_arr.max())
colors = plt.cm.YlGn(norm(oob_acc_arr[order]))

fig, ax = plt.subplots(figsize=(8, 6.2))
ax.scatter(x_pos, y_pos, s=SIZES[order] * 1.6, c=colors,
           edgecolors='#1a5c2a', linewidths=0.45, alpha=0.88)
ax.set_xlim(-0.65, 9.65)
ax.set_ylim(-0.65, 9.65)
ax.set_aspect('equal')
ax.axis('off')
ax.set_title('The Forest: 100 trees  ·  color = OOB accuracy  ·  size = leaf count',
             fontsize=11, pad=10)

sm = plt.cm.ScalarMappable(cmap='YlGn', norm=norm)
sm.set_array([])
cb = fig.colorbar(sm, ax=ax, shrink=0.55, pad=0.02)
cb.set_label('OOB accuracy', fontsize=9)
cb.ax.tick_params(labelsize=8)

fig.tight_layout()
fig.savefig(PLOT_DIR / 'penguins_trees_forest_grid.png', dpi=110)
plt.show()
print("Saved: penguins_trees_forest_grid.png")

# %%
""" [10] Plot E — combined 3-panel (A, B, C side by side)
Compact overview for deciding which single metric to use in the demo.
"""
fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
panels = [
    (oob_acc_arr,           'Per-tree OOB accuracy',      False, None),
    (n_feat_arr + jy,       'Distinct features used',      True,  [1, 2, 3, 4]),
    (disagree_arr * 100,    'Disagreement with forest (%)',False, None),
]
for ax, (y_vals, ylabel, do_yticks, ytick_vals) in zip(axes, panels):
    ax.scatter(n_leaves_arr, y_vals, s=SIZES * 0.65, color=TREE_GREEN,
               alpha=0.55, edgecolors='white', linewidths=0.4)
    ax.set_xlabel('Leaf count', fontsize=9)
    ax.set_ylabel(ylabel, fontsize=9)
    if do_yticks and ytick_vals:
        ax.set_yticks(ytick_vals)
    ax.tick_params(labelsize=8)

fig.suptitle('100 random forest trees  ·  dot size = leaf count', fontsize=11)
fig.tight_layout()
fig.savefig(PLOT_DIR / 'penguins_trees_combined.png', dpi=110)
plt.show()
print("Saved: penguins_trees_combined.png")
