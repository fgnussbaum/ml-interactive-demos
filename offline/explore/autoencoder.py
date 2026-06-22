"""
Autoencoder demo prototype.

Two modes on Fashion-MNIST:
  COMPRESSION — compress/reconstruct all data; explore latent space.
  ANOMALY     — train on all-but-one class; flag the held-out class by high reconstruction error.

Two architectures:
  mlp — sklearn MLPRegressor (dense, tanh, adam); fast, large files (~6MB each).
  cnn — DCGAN-style strided-conv in numpy; ~10K params, tiny files (~85KB each).

Trained models are cached in scripts/models/ and reused on subsequent runs.

Run:  .venv/Scripts/python offline/explore/autoencoder.py
"""
from __future__ import annotations

import warnings
from enum import StrEnum
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_digits
from sklearn.exceptions import ConvergenceWarning

from autoencoder_model import (
    DATASET_META,
    ConvAutoencoder,
    build_architecture,
    cached_cnn_model_path,
    cached_model_path,
    encode_mlp,
    train_or_load_cnn,
    train_or_load_mlp,
)

warnings.filterwarnings("ignore", category=ConvergenceWarning)


# ── Configuration ─────────────────────────────────────────────────────────────

class Dataset(StrEnum):
    DIGITS  = "digits"
    FASHION = "fashion"

class Mode(StrEnum):
    COMPRESSION = "compression"
    ANOMALY     = "anomaly"

DATASET:       Dataset = Dataset.FASHION    # fixed: Fashion-MNIST only
MODE:          Mode    = Mode.COMPRESSION   # ← change: Mode.COMPRESSION or Mode.ANOMALY
BOTTLENECK:    int     = 2                  # ← change: 2, 4, 8, 16, 32 (COMPRESSION only)
DEPTH:         str     = "medium"           # ← change: "shallow" or "medium" (MLP only)
ARCH:          str     = "cnn"              # ← change: "mlp" or "cnn"
ANOMALY_CLASS: int     = 8                  # fixed: Bag class (82% recall, best separation)

FASHION_SAMPLES = 3_000

_ROOT  = Path(__file__).resolve().parent.parent
PLOTS  = _ROOT / "plots" / "autoencoder"
MODELS = _ROOT / "explore" / "models"
PLOTS.mkdir(parents=True, exist_ok=True)
MODELS.mkdir(parents=True, exist_ok=True)

CNN_CHANNELS: tuple[int, int] = (8, 16)  # (ch1, ch2) for DCGAN-style encoder
CNN_EPOCHS:   int              = 100

CLASS_COLORS = [
    "#636EFA", "#EF553B", "#00CC96", "#AB63FA", "#FFA15A",
    "#19D3F3", "#FF6692", "#B6E880", "#FF97FF", "#FECB52",
]


# ── Load dataset ──────────────────────────────────────────────────────────────

#%% Load dataset

meta = DATASET_META[DATASET]

if DATASET == Dataset.DIGITS:
    bunch = load_digits()
    X: np.ndarray = bunch.data / 16.0
    y: np.ndarray = bunch.target.astype(int)
else:
    try:
        from sklearn.datasets import fetch_openml
        print("Fetching Fashion-MNIST from OpenML (cached after first download)...")
        bunch = fetch_openml("Fashion-MNIST", version=1, as_frame=False, parser="auto")
        X = bunch.data[:FASHION_SAMPLES].astype(float) / 255.0
        y = bunch.target[:FASHION_SAMPLES].astype(int)
    except Exception as exc:
        raise RuntimeError(
            "Fashion-MNIST requires internet access on first download. "
            f"Switch to Dataset.DIGITS or check your connection.\n{exc}"
        ) from exc

n_classes = len(np.unique(y))
counts = dict(zip(*np.unique(y, return_counts=True)))
print(f"\nDataset={DATASET}  mode={MODE}  arch={ARCH}  bottleneck={BOTTLENECK}  depth={DEPTH}")
print(f"  {X.shape[0]} samples, {X.shape[1]} features, {n_classes} classes")
print(f"  class counts: {counts}")


# ── Architecture / model path ─────────────────────────────────────────────────

#%% Architecture

_n_tag = len(X) if DATASET == Dataset.FASHION else None

if ARCH == "mlp":
    hl, n_enc = build_architecture(BOTTLENECK, DEPTH, meta["intermediate"])
    print(f"\nArchitecture (MLP): {meta['n_features']} -> {hl} -> {meta['n_features']}")
else:
    ch1, ch2 = CNN_CHANNELS
    print(
        f"\nArchitecture (CNN DCGAN):\n"
        f"  Encoder: Conv(1→{ch1},s2) → Conv({ch1}→{ch2},s2) → GAP → Dense({ch2}→{BOTTLENECK})\n"
        f"  Decoder: Dense({BOTTLENECK}→{ch2}×7×7) → ConvT({ch2}→{ch1},s2) → ConvT({ch1}→1,s2) → sigmoid"
    )
    dummy = ConvAutoencoder(BOTTLENECK, CNN_CHANNELS)
    print(f"  {dummy.count_params():,} trainable parameters")


# ── Train or load ─────────────────────────────────────────────────────────────

#%% Train or load

if MODE == Mode.COMPRESSION:
    X_train = X
    anomaly_label = None
    if ARCH == "mlp":
        mpath = cached_model_path(DATASET, DEPTH, BOTTLENECK, meta["intermediate"], _n_tag, models_dir=MODELS)
        model = train_or_load_mlp(X_train, hl, mpath)
    else:
        mpath = cached_cnn_model_path(DATASET, BOTTLENECK, CNN_CHANNELS, _n_tag, models_dir=MODELS)
        model = train_or_load_cnn(X_train, BOTTLENECK, mpath, CNN_CHANNELS, n_epochs=CNN_EPOCHS)
else:
    mask_normal = y != ANOMALY_CLASS
    X_train = X[mask_normal]
    anomaly_label = meta["class_names"][ANOMALY_CLASS]
    print(f"\nAnomaly class: {ANOMALY_CLASS} ({anomaly_label}), "
          f"training on {mask_normal.sum()} normal samples")
    if ARCH == "mlp":
        mpath = cached_model_path(DATASET, DEPTH, BOTTLENECK, meta["intermediate"], _n_tag, ANOMALY_CLASS, models_dir=MODELS)
        model = train_or_load_mlp(X_train, hl, mpath)
    else:
        mpath = cached_cnn_model_path(DATASET, BOTTLENECK, CNN_CHANNELS, _n_tag, ANOMALY_CLASS, models_dir=MODELS)
        model = train_or_load_cnn(X_train, BOTTLENECK, mpath, CNN_CHANNELS, n_epochs=CNN_EPOCHS)

X_rec = np.clip(model.predict(X), 0.0, 1.0)
mse_all = float(np.mean((X - X_rec) ** 2))
print(f"Reconstruction MSE (all data): {mse_all:.5f}")


# ── Encode ────────────────────────────────────────────────────────────────────

#%% Encode

if ARCH == "mlp":
    Z = encode_mlp(X, model, n_enc)
else:
    Z = model.encode(X)

print(f"\nLatent shape: {Z.shape}")
for d in range(min(Z.shape[1], 4)):
    print(f"  dim {d}: [{Z[:, d].min():.3f}, {Z[:, d].max():.3f}]  mean={Z[:, d].mean():.3f}")


# ── Plot: reconstruction grid ─────────────────────────────────────────────────

#%% Plot: reconstruction grid

class_indices = [int(np.where(y == c)[0][0]) for c in range(n_classes)]
img_shape   = meta["img_shape"]
class_names = meta["class_names"]


def _save_recon_grid(rec: np.ndarray, bn: int, depth: str, arch: str, exc_tag: str = "") -> None:
    """Save 2×n_classes grid of originals (row 1) and reconstructions (row 2)."""
    mse_grid = float(np.mean((X - rec) ** 2))
    fig, axes = plt.subplots(2, n_classes, figsize=(n_classes * 1.2, 3), constrained_layout=True)
    fig.suptitle(
        f"{DATASET} · {MODE} · arch={arch} · bottleneck={bn} · MSE={mse_grid:.4f}",
        fontsize=9,
    )
    for col, idx in enumerate(class_indices):
        per_mse = float(np.mean((X[idx] - rec[idx]) ** 2))
        ax0 = axes[0, col]
        ax0.imshow(X[idx].reshape(img_shape), cmap="gray_r", vmin=0, vmax=1, interpolation="nearest")
        ax0.axis("off")
        ax0.set_title(class_names[y[idx]], fontsize=6, pad=1)
        if col == 0:
            ax0.set_ylabel("Orig", fontsize=7, rotation=0, ha="right", va="center")
        ax1 = axes[1, col]
        ax1.imshow(rec[idx].reshape(img_shape), cmap="gray_r", vmin=0, vmax=1, interpolation="nearest")
        ax1.axis("off")
        ax1.set_title(f"{per_mse:.3f}", fontsize=6, pad=1, color="#888")
        if col == 0:
            ax1.set_ylabel("Recon", fontsize=7, rotation=0, ha="right", va="center")
    out = PLOTS / f"ae_grid_{DATASET}_{depth}_b{bn:02d}_{arch}{exc_tag}.png"
    fig.savefig(out, dpi=150)
    plt.show()
    plt.close(fig)
    print(f"  Saved: {out.name}")


exc_tag = f"_exc{ANOMALY_CLASS}" if MODE == Mode.ANOMALY else ""
_save_recon_grid(X_rec, BOTTLENECK, DEPTH, ARCH, exc_tag)


# ── Plot: latent scatter (COMPRESSION + bottleneck=2) ─────────────────────────

#%% Plot: latent scatter

if MODE == Mode.COMPRESSION and BOTTLENECK == 2:
    fig, ax = plt.subplots(figsize=(7, 6), constrained_layout=True)
    for c in range(n_classes):
        mask  = y == c
        label = class_names[c]
        ax.scatter(Z[mask, 0], Z[mask, 1],
                   c=CLASS_COLORS[c % len(CLASS_COLORS)],
                   label=label, s=10, alpha=0.7, linewidths=0)
        cx, cy = Z[mask, 0].mean(), Z[mask, 1].mean()
        ax.text(cx, cy, label if DATASET == Dataset.FASHION else str(c),
                fontsize=7 if DATASET == Dataset.FASHION else 10,
                fontweight="bold", color=CLASS_COLORS[c % len(CLASS_COLORS)],
                ha="center", va="center",
                bbox=dict(facecolor="white", alpha=0.6, boxstyle="round,pad=0.1", edgecolor="none"))
    ax.set_xlabel("Latent dim 0")
    ax.set_ylabel("Latent dim 1")
    ax.set_title(
        f"2D latent space · {DATASET} · arch={ARCH} · depth={DEPTH}\n"
        "(colored by true class — not used during training)",
        fontsize=9,
    )
    ax.legend(fontsize=6, loc="best", markerscale=2, framealpha=0.8, ncol=2)
    out = PLOTS / f"ae_latent_{DATASET}_{DEPTH}_{ARCH}.png"
    fig.savefig(out, dpi=150)
    plt.show()
    plt.close(fig)
    print(f"Saved: {out}")
else:
    print("Latent scatter: skipped (requires COMPRESSION mode + BOTTLENECK=2)")


# ── Plot: MSE sweep (COMPRESSION mode) ───────────────────────────────────────

#%% Plot: MSE sweep

if MODE == Mode.COMPRESSION:
    print("\nMSE sweep across bottleneck sizes...")
    SWEEP_SIZES = [2, 4, 8, 16, 32]

    print("Saving reconstruction grids per bottleneck...")
    if ARCH == "mlp":
        mse_shallow: list[float] = []
        mse_medium:  list[float] = []
        for bn in SWEEP_SIZES:
            for depth, store in [("shallow", mse_shallow), ("medium", mse_medium)]:
                hl_sw, _ = build_architecture(bn, depth, meta["intermediate"])
                mp = cached_model_path(DATASET, depth, bn, meta["intermediate"], _n_tag, models_dir=MODELS)
                m  = train_or_load_mlp(X, hl_sw, mp)
                rec = np.clip(m.predict(X), 0.0, 1.0)
                store.append(float(np.mean((X - rec) ** 2)))
                _save_recon_grid(rec, bn, depth, ARCH)
        fig, ax = plt.subplots(figsize=(6, 4), constrained_layout=True)
        ax.plot(SWEEP_SIZES, mse_shallow, "o-", color="#636EFA", lw=2, ms=6, label="Shallow (MLP)")
        ax.plot(SWEEP_SIZES, mse_medium,  "s-", color="#EF553B", lw=2, ms=6, label="Medium (MLP)")
    else:
        mse_cnn: list[float] = []
        for bn in SWEEP_SIZES:
            mp  = cached_cnn_model_path(DATASET, bn, CNN_CHANNELS, _n_tag, models_dir=MODELS)
            m   = train_or_load_cnn(X, bn, mp, CNN_CHANNELS, n_epochs=CNN_EPOCHS)
            rec = np.clip(m.predict(X), 0.0, 1.0)
            mse_cnn.append(float(np.mean((X - rec) ** 2)))
            _save_recon_grid(rec, bn, DEPTH, ARCH)
        fig, ax = plt.subplots(figsize=(6, 4), constrained_layout=True)
        ax.plot(SWEEP_SIZES, mse_cnn, "o-", color="#00CC96", lw=2, ms=6, label=f"CNN ch={CNN_CHANNELS}")

    ax.set_xlabel("Bottleneck size (latent dimensions)")
    ax.set_ylabel("Reconstruction MSE")
    ax.set_title(f"Quality vs. compression · {DATASET} · arch={ARCH}", fontsize=10)
    ax.set_xticks(SWEEP_SIZES)
    ax.legend()
    ax.grid(True, alpha=0.3)
    out = PLOTS / f"ae_mse_sweep_{DATASET}_{ARCH}.png"
    fig.savefig(out, dpi=150)
    plt.show()
    plt.close(fig)
    print(f"Saved: {out}")


# ── Plot: anomaly reconstruction error histogram ──────────────────────────────

#%% Plot: anomaly histogram

if MODE == Mode.ANOMALY:
    per_mse = np.mean((X - X_rec) ** 2, axis=1)
    normal_mse  = per_mse[y != ANOMALY_CLASS]
    anomaly_mse = per_mse[y == ANOMALY_CLASS]

    threshold = float(np.percentile(normal_mse, 95))
    recall = float(np.mean(anomaly_mse > threshold))
    fpr    = float(np.mean(normal_mse > threshold))
    print(f"\nAnomaly stats (threshold = 95th pct of normal = {threshold:.5f}):")
    print(f"  Normal  (n={len(normal_mse)}): mean={normal_mse.mean():.5f}")
    print(f"  Anomaly (n={len(anomaly_mse)}): mean={anomaly_mse.mean():.5f}")
    print(f"  Recall: {recall:.2%}   FPR: {fpr:.2%}")

    bins = np.linspace(0, max(normal_mse.max(), anomaly_mse.max()) * 1.05, 60)
    fig, ax = plt.subplots(figsize=(7, 4), constrained_layout=True)
    ax.hist(normal_mse,  bins=bins, color="#636EFA", alpha=0.7,
            label=f"Normal classes (n={len(normal_mse)})")
    ax.hist(anomaly_mse, bins=bins, color="#EF553B", alpha=0.7,
            label=f"Anomaly: {anomaly_label} (n={len(anomaly_mse)})")
    ax.axvline(threshold, color="black", lw=1.5, ls="--",
               label=f"95th pct threshold = {threshold:.4f}\n"
                     f"recall={recall:.0%}  FPR={fpr:.0%}")
    ax.set_xlabel("Reconstruction MSE (per sample)")
    ax.set_ylabel("Count")
    ax.set_title(
        f"Anomaly detection · {DATASET} · arch={ARCH} · bottleneck={BOTTLENECK}\n"
        f"Anomaly class: {ANOMALY_CLASS} ({anomaly_label})",
        fontsize=9,
    )
    ax.legend(fontsize=8)
    out = PLOTS / f"ae_anomaly_hist_{DATASET}_{ARCH}_b{BOTTLENECK}_c{ANOMALY_CLASS}.png"
    fig.savefig(out, dpi=150)
    plt.show()
    plt.close(fig)
    print(f"Saved: {out}")


# ── Plot: anomaly sample grid ─────────────────────────────────────────────────

#%% Plot: anomaly sample grid

if MODE == Mode.ANOMALY:
    per_mse = np.mean((X - X_rec) ** 2, axis=1)
    N_COLS = 8

    anomaly_idx = np.where(y == ANOMALY_CLASS)[0]
    normal_idx  = np.where(y != ANOMALY_CLASS)[0]
    top_anomaly = anomaly_idx[np.argsort(per_mse[anomaly_idx])[::-1][:N_COLS]]
    top_normal  = normal_idx[np.argsort(per_mse[normal_idx])[:N_COLS]]

    fig, axes = plt.subplots(4, N_COLS, figsize=(N_COLS * 1.2, 5.5), constrained_layout=True)
    fig.suptitle(
        f"Rows 1-2: best-reconstructed normal  |  Rows 3-4: worst-reconstructed anomaly ({anomaly_label})\n"
        f"{DATASET} · arch={ARCH} · bottleneck={BOTTLENECK}",
        fontsize=8,
    )
    row_meta = [
        (top_normal,  False, "Norm orig"),
        (top_normal,  True,  "Norm recon"),
        (top_anomaly, False, "Anom orig"),
        (top_anomaly, True,  "Anom recon"),
    ]
    for row, (idx_arr, use_recon, row_label) in enumerate(row_meta):
        for col in range(N_COLS):
            ax = axes[row, col]
            if col < len(idx_arr):
                idx = idx_arr[col]
                img = X_rec[idx] if use_recon else X[idx]
                ax.imshow(img.reshape(img_shape), cmap="gray_r", vmin=0, vmax=1, interpolation="nearest")
                if use_recon:
                    color = "#cc0000" if row >= 2 else "#555"
                    ax.set_title(f"{per_mse[idx]:.3f}", fontsize=5, pad=1, color=color)
            ax.axis("off")
        axes[row, 0].set_ylabel(row_label, fontsize=6, rotation=0, ha="right", va="center")

    out = PLOTS / f"ae_anomaly_grid_{DATASET}_{ARCH}_b{BOTTLENECK}_c{ANOMALY_CLASS}.png"
    fig.savefig(out, dpi=150)
    plt.show()
    plt.close(fig)
    print(f"Saved: {out}")
