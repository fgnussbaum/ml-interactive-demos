"""
Precompute all data for the autoencoder demo (site/data/autoencoder.json).

Fashion-MNIST only, MLP (dense tanh, adam):
  Compression : 5 bottleneck sizes × 2 depths = 10 models
  Anomaly     : bottleneck=8, depth=medium, Bag class (8) held out

Models are cached to offline/models/autoencoder/ and reused on subsequent runs.
Call build_payload() to produce the dict written by gen_autoencoder.py.
"""
from __future__ import annotations

import time
import warnings
from pathlib import Path

import joblib
import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.neural_network import MLPRegressor

warnings.filterwarnings("ignore", category=ConvergenceWarning)


# ── Constants ──────────────────────────────────────────────────────────────────

BOTTLENECK_SIZES   = [2, 4, 8, 16, 32]
DEPTHS             = ["shallow", "medium"]
N_SAMPLES          = 3_000
ANOMALY_CLASS      = 8
ANOMALY_BOTTLENECK = 8
ANOMALY_DEPTH      = "medium"
N_GRID             = 8      # samples per row in anomaly grid
INTERMEDIATE       = 128    # hidden-layer width for "medium" depth
TSNE_PERPLEXITY    = 30     # t-SNE neighbourhood size
TSNE_SEED          = 42

CLASS_NAMES: list[str] = [
    "T-shirt", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal",  "Shirt",   "Sneaker",  "Bag",   "Ankle boot",
]

_ROOT      = Path(__file__).resolve().parent.parent   # offline/
MODELS_DIR = _ROOT / "models" / "autoencoder"


# ── MLP helpers ────────────────────────────────────────────────────────────────

def _build_arch(bottleneck: int, depth: str) -> tuple[tuple[int, ...], int]:
    """Return (hidden_layer_sizes, n_encoder_layers)."""
    if depth == "shallow":
        return (bottleneck,), 1
    return (INTERMEDIATE, bottleneck, INTERMEDIATE), 2


def _encode(X: np.ndarray, model: MLPRegressor, n_enc: int) -> np.ndarray:
    """Partial tanh forward pass through the first n_enc encoder weight layers."""
    a = X
    for i in range(n_enc):
        a = np.tanh(a @ model.coefs_[i] + model.intercepts_[i])
    return a


def _model_path(bottleneck: int, depth: str, anomaly: bool = False) -> Path:
    h_tag   = f"_h{INTERMEDIATE}" if depth == "medium" else ""
    exc_tag = f"_exc{ANOMALY_CLASS}" if anomaly else ""
    return MODELS_DIR / f"ae_fashion_{depth}_b{bottleneck}{h_tag}_n{N_SAMPLES}{exc_tag}.joblib"


def _train_or_load(X_train: np.ndarray, hl: tuple[int, ...], path: Path) -> MLPRegressor:
    if path.exists():
        print(f"  loaded  {path.name}")
        return joblib.load(path)
    print(f"  training {path.name}...", end="", flush=True)
    t0 = time.perf_counter()
    m = MLPRegressor(
        hidden_layer_sizes=hl,
        activation="tanh",
        solver="adam",
        max_iter=1_000,
        random_state=42,
        tol=1e-5,
        learning_rate_init=0.001,
    )
    m.fit(X_train, X_train)
    print(f" {time.perf_counter() - t0:.1f}s  (n_iter={m.n_iter_})")
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(m, path)
    return m


# ── Data ───────────────────────────────────────────────────────────────────────

def _load_fashion() -> tuple[np.ndarray, np.ndarray]:
    """Return (X, y): first N_SAMPLES Fashion-MNIST images normalised to [0, 1]."""
    from sklearn.datasets import fetch_openml  # noqa: PLC0415
    print("Fetching Fashion-MNIST (cached after first download)...")
    bunch = fetch_openml("Fashion-MNIST", version=1, as_frame=False, parser="auto")
    X = bunch.data[:N_SAMPLES].astype(np.float64) / 255.0
    y = bunch.target[:N_SAMPLES].astype(int)
    print(f"  {X.shape[0]} samples, {X.shape[1]} features, {len(np.unique(y))} classes")
    return X, y


# ── Payload ────────────────────────────────────────────────────────────────────

def _to_uint8(arr: np.ndarray) -> list[list[int]]:
    """Convert float [0, 1] image array (N, 784) to list of uint8 int lists."""
    return np.clip(arr * 255, 0, 255).round().astype(int).tolist()


def _round_xy(arr: np.ndarray, dp: int) -> list[list[float]]:
    """Round an (N, 2) coordinate array to `dp` decimals as a JSON-ready list."""
    return [[round(float(a), dp), round(float(b), dp)] for a, b in arr]


def build_payload() -> dict:
    """Train (or load cached) all 11 models; return the JSON-ready payload dict."""
    X, y = _load_fashion()
    n_classes = len(np.unique(y))

    # One representative per class (first occurrence in the dataset slice)
    class_idx = [int(np.where(y == c)[0][0]) for c in range(n_classes)]
    samples_X = X[class_idx]  # (10, 784)

    # ── Compression ────────────────────────────────────────────────────────────
    print("\n=== Compression models ===")
    from sklearn.manifold import TSNE  # noqa: PLC0415  (heavy, only needed here)

    models_data: dict[str, dict] = {}
    latent_configs: dict[str, dict] = {}

    for bn in BOTTLENECK_SIZES:
        for depth in DEPTHS:
            key = f"b{bn}_{depth}"
            hl, n_enc = _build_arch(bn, depth)
            model = _train_or_load(X, hl, _model_path(bn, depth))

            rec_samples = np.clip(model.predict(samples_X), 0.0, 1.0)
            rec_all     = np.clip(model.predict(X), 0.0, 1.0)
            mse         = float(np.mean((X - rec_all) ** 2))
            models_data[key] = {
                "mse": round(mse, 5),
                "reconstructions": _to_uint8(rec_samples),
            }

            # Latent views for every config: first two bottleneck dims (exact) +
            # a 2D t-SNE of the full bottleneck. dp=3 for feat2 (small tanh range),
            # dp=2 for t-SNE (large coordinate range).
            Z = _encode(X, model, n_enc)
            t0 = time.perf_counter()
            tsne = TSNE(n_components=2, perplexity=TSNE_PERPLEXITY,
                        random_state=TSNE_SEED).fit_transform(Z)
            latent_configs[key] = {
                "feat2": _round_xy(Z[:, :2], 3),
                "tsne":  _round_xy(tsne, 2),
            }
            print(f"  {key}: MSE={mse:.5f}  (t-SNE {time.perf_counter() - t0:.1f}s)")

    # ── Anomaly ────────────────────────────────────────────────────────────────
    print("\n=== Anomaly model ===")
    mask_normal  = y != ANOMALY_CLASS
    hl_a, _      = _build_arch(ANOMALY_BOTTLENECK, ANOMALY_DEPTH)
    model_a      = _train_or_load(X[mask_normal], hl_a, _model_path(ANOMALY_BOTTLENECK, ANOMALY_DEPTH, anomaly=True))

    rec_all_a = np.clip(model_a.predict(X), 0.0, 1.0)
    per_mse   = np.mean((X - rec_all_a) ** 2, axis=1)

    normal_mse  = per_mse[y != ANOMALY_CLASS]
    anomaly_mse = per_mse[y == ANOMALY_CLASS]
    threshold   = float(np.percentile(normal_mse, 95))
    recall      = float(np.mean(anomaly_mse > threshold))
    fpr         = float(np.mean(normal_mse > threshold))
    print(f"  threshold={threshold:.5f}  recall={recall:.2%}  FPR={fpr:.2%}")

    anomaly_idx = np.where(y == ANOMALY_CLASS)[0]
    normal_idx  = np.where(y != ANOMALY_CLASS)[0]
    top_anomaly = anomaly_idx[np.argsort(per_mse[anomaly_idx])[::-1][:N_GRID]]
    top_normal  = normal_idx[np.argsort(per_mse[normal_idx])[:N_GRID]]

    return {
        "class_names": CLASS_NAMES,
        "compression": {
            "samples": {
                "images": _to_uint8(samples_X),
                "labels": list(range(n_classes)),
            },
            "models": models_data,
            "latent": {
                "labels": y.tolist(),       # shared across all configs
                "configs": latent_configs,  # keys: "b{size}_{depth}" → {feat2, tsne}
            },
        },
        "anomaly": {
            "anomaly_class": ANOMALY_CLASS,
            "per_sample_mse": [round(float(v), 5) for v in per_mse],
            "labels": y.tolist(),
            "threshold": round(threshold, 5),
            "recall": round(recall, 4),
            "fpr": round(fpr, 4),
            "normal_mean_mse":  round(float(normal_mse.mean()), 5),
            "anomaly_mean_mse": round(float(anomaly_mse.mean()), 5),
            "grid": {
                "normal_images":  _to_uint8(X[top_normal]),
                "normal_recons":  _to_uint8(rec_all_a[top_normal]),
                "anomaly_images": _to_uint8(X[top_anomaly]),
                "anomaly_recons": _to_uint8(rec_all_a[top_anomaly]),
                "normal_mse":     [round(float(v), 5) for v in per_mse[top_normal]],
                "anomaly_mse":    [round(float(v), 5) for v in per_mse[top_anomaly]],
            },
        },
    }
