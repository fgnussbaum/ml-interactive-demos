"""
Autoencoder t-SNE comparison side-script.

Loads pre-trained models from scripts/models/ (run autoencoder.py first with
COMPRESSION mode to populate the cache), then produces a 2×N comparison panel:
  - Direct 2D latent (bottleneck=2, exact coordinates)
  - t-SNE of bottleneck=2 latent
  - t-SNE of bottleneck=8 latent
  - t-SNE of raw pixels (baseline, no autoencoder)

Run:  .venv/Scripts/python offline/explore/autoencoder_tsne.py
"""
from __future__ import annotations

import sys
import time
import warnings
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_digits
from sklearn.exceptions import ConvergenceWarning
from sklearn.manifold import TSNE

sys.path.insert(0, str(Path(__file__).parent))
from autoencoder_model import (
    cached_cnn_model_path,
    cached_model_path,
    encode_mlp,
)

warnings.filterwarnings("ignore", category=ConvergenceWarning)


# ── Configuration ─────────────────────────────────────────────────────────────

DATASET = "fashion"   # ← change: "digits" or "fashion"
ARCH    = "cnn"       # ← change: "mlp" or "cnn"
DEPTH   = "medium"    # ← change: "shallow" or "medium" (MLP only)
FASHION_SAMPLES      = 3_000
FASHION_INTERMEDIATE = 128   # MLP only; must match DATASET_META["fashion"]["intermediate"]
CNN_CHANNELS: tuple[int, int] = (8, 16)

TSNE_PERPLEXITY = 30
TSNE_SEED       = 42

_ROOT  = Path(__file__).parent.parent
PLOTS  = _ROOT / "plots/autoencoder/"
MODELS = _ROOT / "scripts/models/"
PLOTS.mkdir(parents=True, exist_ok=True)

CLASS_COLORS = [
    "#636EFA", "#EF553B", "#00CC96", "#AB63FA", "#FFA15A",
    "#19D3F3", "#FF6692", "#B6E880", "#FF97FF", "#FECB52",
]

FASHION_CLASS_NAMES = [
    "T-shirt", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot",
]


# ── Helpers ───────────────────────────────────────────────────────────────────

def _load_model_and_encode(bottleneck: int, X: np.ndarray) -> np.ndarray:
    """Load cached model and return latent representations."""
    _n = FASHION_SAMPLES if DATASET == "fashion" else None
    if ARCH == "cnn":
        mp = cached_cnn_model_path(DATASET, bottleneck, CNN_CHANNELS, _n, models_dir=MODELS)
        if not mp.exists():
            raise FileNotFoundError(
                f"Model not found: {mp}\n"
                "Run autoencoder.py with ARCH='cnn' and MODE=COMPRESSION first."
            )
        m = joblib.load(mp)
        return m.encode(X)
    else:
        mp = cached_model_path(DATASET, DEPTH, bottleneck, FASHION_INTERMEDIATE, _n, models_dir=MODELS)
        if not mp.exists():
            raise FileNotFoundError(
                f"Model not found: {mp}\n"
                "Run autoencoder.py with ARCH='mlp' and MODE=COMPRESSION first."
            )
        m = joblib.load(mp)
        n_enc = 1 if DEPTH == "shallow" else 2
        return encode_mlp(X, m, n_enc)


def scatter_panel(ax: plt.Axes, emb: np.ndarray, labels: np.ndarray,
                  class_names: list[str], title: str) -> None:
    """Scatter a 2D embedding colored by class with centroid labels.

    Args:
        ax: Target Axes.
        emb: Shape (n, 2) embedding coordinates.
        labels: Integer class labels.
        class_names: Human-readable class names per index.
        title: Panel title.
    """
    n_classes = len(class_names)
    for c in range(n_classes):
        mask = labels == c
        ax.scatter(emb[mask, 0], emb[mask, 1],
                   c=CLASS_COLORS[c % len(CLASS_COLORS)],
                   label=class_names[c], s=8, alpha=0.6, linewidths=0)
        cx, cy = emb[mask, 0].mean(), emb[mask, 1].mean()
        ax.text(cx, cy, class_names[c] if n_classes > 10 else str(c),
                fontsize=7, fontweight="bold",
                color=CLASS_COLORS[c % len(CLASS_COLORS)],
                ha="center", va="center",
                bbox=dict(facecolor="white", alpha=0.5, boxstyle="round,pad=0.1", edgecolor="none"))
    ax.set_title(title, fontsize=8)
    ax.axis("off")


# ── Load dataset ──────────────────────────────────────────────────────────────

#%% Load dataset

if DATASET == "digits":
    bunch = load_digits()
    X: np.ndarray = bunch.data / 16.0
    y: np.ndarray = bunch.target.astype(int)
    class_names = [str(i) for i in range(10)]
else:
    from sklearn.datasets import fetch_openml
    print("Fetching Fashion-MNIST...")
    bunch = fetch_openml("Fashion-MNIST", version=1, as_frame=False, parser="auto")
    X = bunch.data[:FASHION_SAMPLES].astype(float) / 255.0
    y = bunch.target[:FASHION_SAMPLES].astype(int)
    class_names = FASHION_CLASS_NAMES

print(f"Dataset: {DATASET}  shape: {X.shape}")


# ── Load models and encode ────────────────────────────────────────────────────

#%% Load models

configs_to_compare = [2, 8]   # bottleneck sizes for latent comparison

latents: dict[int, np.ndarray] = {}
for bn in configs_to_compare:
    latents[bn] = _load_model_and_encode(bn, X)
    print(f"  Loaded bottleneck={bn}: latent shape {latents[bn].shape}, "
          f"range [{latents[bn].min():.3f}, {latents[bn].max():.3f}]")


# ── Run t-SNE embeddings ──────────────────────────────────────────────────────

#%% t-SNE

print("\nRunning t-SNE (may take 10-30s each)...")

def run_tsne(data: np.ndarray, label: str) -> np.ndarray:
    """Run t-SNE and print timing.

    Args:
        data: Input array (n_samples, n_features).
        label: Human-readable label for progress output.

    Returns:
        2D embedding, shape (n_samples, 2).
    """
    t0 = time.perf_counter()
    emb = TSNE(n_components=2, perplexity=TSNE_PERPLEXITY,
               random_state=TSNE_SEED).fit_transform(data)
    print(f"  t-SNE {label}: {time.perf_counter() - t0:.1f}s")
    return emb

tsne_raw   = run_tsne(X,             "raw pixels")
tsne_lat2  = run_tsne(latents[2],    "latent-2")
tsne_lat8  = run_tsne(latents[8],    "latent-8")


# ── Plot: 4-panel comparison ──────────────────────────────────────────────────

#%% Plot: comparison

fig, axes = plt.subplots(2, 2, figsize=(12, 11), constrained_layout=True)
fig.suptitle(
    f"Latent space structure comparison · {DATASET} · arch={ARCH}\n"
    "(all panels colored by true class — not used during training)",
    fontsize=10,
)

scatter_panel(axes[0, 0], latents[2], y, class_names,
              "Direct 2D latent (bottleneck=2)\nexact coordinates, no projection")
scatter_panel(axes[0, 1], tsne_lat2, y, class_names,
              "t-SNE of latent-2\nsame data, t-SNE projected")
scatter_panel(axes[1, 0], tsne_lat8, y, class_names,
              "t-SNE of latent-8 (better compression)\nstill clusters — richer representation")
scatter_panel(axes[1, 1], tsne_raw, y, class_names,
              "t-SNE of raw pixels (64D/784D)\nbaseline: no autoencoder")

for ax in axes.flat:
    ax.legend(title="Class", fontsize=5, title_fontsize=5, loc="lower right",
              markerscale=2, framealpha=0.7, ncol=2)

out = PLOTS / f"ae_tsne_comparison_{DATASET}_{ARCH}.png"
fig.savefig(out, dpi=150)
plt.show()
plt.close(fig)
print(f"\nSaved: {out}")
