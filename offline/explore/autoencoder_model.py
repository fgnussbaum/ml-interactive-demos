"""
Autoencoder model building blocks: dense MLP helpers and DCGAN-style CNN.

Dense MLP helpers (factored from autoencoder.py):
  build_architecture, encode_mlp, cached_model_path, train_or_load_mlp

DCGAN-style strided-conv autoencoder:
  Train:     _TorchConvAE  (nn.Module, requires torch; fast ConvTranspose backprop)
  Inference: ConvAutoencoder (pure numpy; no backward needed, forward-only)
  Weights transfer automatically: train with torch, export to numpy, cache as ConvAutoencoder.

Architecture (28×28 grayscale input):
  Encoder: Conv(1→ch1, 3×3, s=2) → tanh → Conv(ch1→ch2, 3×3, s=2) → tanh
           → GlobalAvgPool → Linear(ch2→bn) → tanh
  Decoder: Linear(bn→ch2×7×7) → tanh → reshape → ConvT(ch2→ch1, 4×4, s=2) → tanh
           → ConvT(ch1→1, 4×4, s=2) → sigmoid

Run:  .venv/Scripts/python offline/explore/autoencoder_model.py   (runs a self-test)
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

MODELS_DIR = Path("scripts/models/")
_ACTIVATION = "tanh"
_MAX_ITER   = 1000

DATASET_META: dict[str, dict] = {
    "digits": {
        "n_features": 64, "img_shape": (8, 8), "intermediate": 32,
        "class_names": [str(i) for i in range(10)],
    },
    "fashion": {
        "n_features": 784, "img_shape": (28, 28), "intermediate": 128,
        "class_names": ["T-shirt", "Trouser", "Pullover", "Dress", "Coat",
                        "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"],
    },
}


# ── Dense MLP helpers ─────────────────────────────────────────────────────────

def build_architecture(bottleneck: int, depth: str, intermediate: int) -> tuple[tuple[int, ...], int]:
    """Return (hidden_layer_sizes, n_encoder_layers) for MLP autoencoder.

    Args:
        bottleneck: Bottleneck (latent) layer size.
        depth: "shallow" (direct) or "medium" (one hidden layer per side).
        intermediate: Hidden-layer width for medium depth.

    Returns:
        Tuple of (hidden_layer_sizes, n_encoder_layers).
    """
    if depth == "shallow":
        return (bottleneck,), 1
    return (intermediate, bottleneck, intermediate), 2


def encode_mlp(X: np.ndarray, model: MLPRegressor, n_encoder_layers: int) -> np.ndarray:
    """Partial tanh forward pass through encoder layers of a trained MLPRegressor.

    Args:
        X: Input features (n_samples, n_features).
        model: Fitted MLPRegressor.
        n_encoder_layers: Number of weight layers to traverse to reach bottleneck.

    Returns:
        Latent representations (n_samples, bottleneck).
    """
    a = X
    for i in range(n_encoder_layers):
        a = np.tanh(a @ model.coefs_[i] + model.intercepts_[i])
    return a


def cached_model_path(
    dataset: str,
    depth: str,
    bottleneck: int,
    intermediate: int,
    n_samples: int | None = None,
    anomaly_class: int | None = None,
    models_dir: Path = MODELS_DIR,
) -> Path:
    """Canonical cache path for a trained MLPRegressor autoencoder.

    Args:
        dataset: Dataset slug.
        depth: "shallow" or "medium".
        bottleneck: Bottleneck size.
        intermediate: Hidden-layer width (medium only; ignored for shallow).
        n_samples: Sample count (prevents stale cache hits after data changes).
        anomaly_class: If set, model was trained with this class excluded.
        models_dir: Directory for cached models.

    Returns:
        Path to .joblib file.
    """
    h_tag   = f"_h{intermediate}"    if depth == "medium"          else ""
    n_tag   = f"_n{n_samples}"       if n_samples is not None      else ""
    exc_tag = f"_exc{anomaly_class}" if anomaly_class is not None  else ""
    return models_dir / f"ae_{dataset}_{depth}_b{bottleneck}{h_tag}{n_tag}{exc_tag}.joblib"


def cached_cnn_model_path(
    dataset: str,
    bottleneck: int,
    channels: tuple[int, int] = (8, 16),
    n_samples: int | None = None,
    anomaly_class: int | None = None,
    models_dir: Path = MODELS_DIR,
) -> Path:
    """Canonical cache path for a trained ConvAutoencoder.

    Args:
        dataset: Dataset slug.
        bottleneck: Bottleneck size.
        channels: (ch1, ch2) channel counts for the two conv layers.
        n_samples: Sample count (prevents stale cache hits after data changes).
        anomaly_class: If set, model was trained with this class excluded.
        models_dir: Directory for cached models.

    Returns:
        Path to .joblib file.
    """
    ch_tag  = f"_ch{channels[0]}x{channels[1]}"
    n_tag   = f"_n{n_samples}"       if n_samples is not None     else ""
    exc_tag = f"_exc{anomaly_class}" if anomaly_class is not None else ""
    return models_dir / f"ae_{dataset}_cnn_b{bottleneck}{ch_tag}{n_tag}{exc_tag}.joblib"


def train_or_load_mlp(X_train: np.ndarray, hl: tuple[int, ...], path: Path) -> MLPRegressor:
    """Return cached MLP model if available, else train, cache, and return.

    Args:
        X_train: Training data (target = X_train, self-supervised).
        hl: hidden_layer_sizes for MLPRegressor.
        path: Cache file path (.joblib).

    Returns:
        Fitted MLPRegressor.
    """
    if path.exists():
        print(f"  loaded:  {path.name}")
        return joblib.load(path)
    print(f"  training {path.name}...", end="", flush=True)
    t0 = time.perf_counter()
    m = MLPRegressor(
        hidden_layer_sizes=hl,
        activation=_ACTIVATION,
        solver="adam",
        max_iter=_MAX_ITER,
        random_state=42,
        tol=1e-5,
        learning_rate_init=0.001,
    )
    m.fit(X_train, X_train)
    print(f" {time.perf_counter() - t0:.1f}s (n_iter={m.n_iter_})")
    joblib.dump(m, path)
    return m


# ── Convolution utilities (im2col / col2im) ───────────────────────────────────

def _im2col(
    X: np.ndarray, kH: int, kW: int, stride: int, pad: int
) -> tuple[np.ndarray, tuple[int, int, int]]:
    """Extract sliding windows as column matrix using stride tricks.

    Args:
        X: Input array (N, C, H, W).
        kH: Kernel height.
        kW: Kernel width.
        stride: Convolution stride.
        pad: Zero-padding on each spatial side.

    Returns:
        Tuple of (col array (N*oH*oW, C*kH*kW), (N, oH, oW)).
    """
    N, C, H, W = X.shape
    oH = (H + 2 * pad - kH) // stride + 1
    oW = (W + 2 * pad - kW) // stride + 1
    if pad > 0:
        X = np.pad(X, ((0, 0), (0, 0), (pad, pad), (pad, pad)))
    s = X.strides
    col = np.lib.stride_tricks.as_strided(
        X,
        shape=(N, C, kH, kW, oH, oW),
        strides=(s[0], s[1], s[2], s[3], s[2] * stride, s[3] * stride),
    )
    return col.transpose(0, 4, 5, 1, 2, 3).reshape(N * oH * oW, C * kH * kW).copy(), (N, oH, oW)


def _col2im(
    dcol: np.ndarray,
    X_shape: tuple[int, int, int, int],
    kH: int,
    kW: int,
    stride: int,
    pad: int,
) -> np.ndarray:
    """Accumulate column gradients back to image gradient (inverse of _im2col).

    Args:
        dcol: Gradient array (N*oH*oW, C*kH*kW).
        X_shape: Original (unpadded) input shape (N, C, H, W).
        kH: Kernel height.
        kW: Kernel width.
        stride: Convolution stride.
        pad: Zero-padding used in the forward pass.

    Returns:
        Input gradient (N, C, H, W).
    """
    N, C, H, W = X_shape
    oH = (H + 2 * pad - kH) // stride + 1
    oW = (W + 2 * pad - kW) // stride + 1
    dX_pad = np.zeros((N, C, H + 2 * pad, W + 2 * pad), dtype=dcol.dtype)
    dcol_r = dcol.reshape(N, oH, oW, C, kH, kW).transpose(0, 3, 4, 5, 1, 2)
    for i in range(kH):
        for j in range(kW):
            dX_pad[:, :, i:i + oH * stride:stride, j:j + oW * stride:stride] += dcol_r[:, :, i, j, :, :]
    return dX_pad[:, :, pad:pad + H, pad:pad + W] if pad > 0 else dX_pad


# ── Layer classes (numpy inference) ──────────────────────────────────────────

class _ConvLayer:
    """Conv2d forward pass (inference). No backward needed."""

    def __init__(self, in_ch: int, out_ch: int, kernel: int = 3, stride: int = 1, pad: int = 1) -> None:
        self.W = np.zeros((out_ch, in_ch, kernel, kernel), dtype=np.float32)
        self.b = np.zeros(out_ch, dtype=np.float32)
        self.stride, self.pad, self.kernel = stride, pad, kernel

    def forward(self, X: np.ndarray) -> np.ndarray:
        """X: (N,C,H,W) → (N,out_ch,oH,oW)."""
        col, (N, oH, oW) = _im2col(X, self.kernel, self.kernel, self.stride, self.pad)
        W_col = self.W.reshape(self.W.shape[0], -1)
        out = col @ W_col.T + self.b
        return out.reshape(N, oH, oW, self.W.shape[0]).transpose(0, 3, 1, 2).astype(np.float32)


class _ConvTransposeLayer:
    """ConvTranspose2d forward pass (inference) via scatter + standard convolution.

    Convention matches PyTorch ConvTranspose2d: weights are stored as
    (in_ch, out_ch, kH, kW) and copied directly (no flip). Both implementations
    flip the kernel before cross-correlation, so they cancel.

    With kernel=4, stride=2, pad=1: output doubles each spatial dimension.
      7 → 14,  14 → 28
    """

    def __init__(self, in_ch: int, out_ch: int, kernel: int = 4, stride: int = 2, pad: int = 1) -> None:
        self.W = np.zeros((in_ch, out_ch, kernel, kernel), dtype=np.float32)
        self.b = np.zeros(out_ch, dtype=np.float32)
        self.in_ch, self.out_ch = in_ch, out_ch
        self.kernel, self.stride, self.pad = kernel, stride, pad

    def forward(self, X: np.ndarray) -> np.ndarray:
        """X: (N,in_ch,H,W) → (N,out_ch,H*stride,W*stride)."""
        N, C, H, Wi = X.shape
        s = self.stride
        Xs = np.zeros((N, C, (H - 1) * s + 1, (Wi - 1) * s + 1), dtype=X.dtype)
        Xs[:, :, ::s, ::s] = X
        k = self.kernel
        full_pad = k - 1 - self.pad
        W_flip    = self.W[:, :, ::-1, ::-1]
        W_as_conv = W_flip.transpose(1, 0, 2, 3).astype(np.float32)
        col, (N_, oH, oW) = _im2col(Xs, k, k, stride=1, pad=full_pad)
        W_col = W_as_conv.reshape(self.out_ch, -1)
        out = col @ W_col.T + self.b
        return out.reshape(N, oH, oW, self.out_ch).transpose(0, 3, 1, 2).astype(np.float32)


class _DenseLayer:
    """Fully connected layer (affine transform, inference only)."""

    def __init__(self, in_dim: int, out_dim: int) -> None:
        self.W = np.zeros((in_dim, out_dim), dtype=np.float32)
        self.b = np.zeros(out_dim, dtype=np.float32)

    def forward(self, X: np.ndarray) -> np.ndarray:
        """X: (N, in_dim) → (N, out_dim)."""
        return X @ self.W + self.b


# ── ConvAutoencoder (numpy inference) ────────────────────────────────────────

class ConvAutoencoder:
    """DCGAN-style strided-conv autoencoder (pure numpy, inference-only, 28×28 input).

    Weights are populated by train_or_load_cnn() after training with PyTorch.
    Uses only forward passes so the col2im backward-pass bottleneck is irrelevant.

    Attributes:
        bottleneck: Latent dimension.
        ch1: First conv channel count.
        ch2: Second conv channel count.
    """

    IMG_H = IMG_W = 28
    FEAT_H = FEAT_W = 7  # after 2× stride-2 convolutions: 28→14→7

    def __init__(self, bottleneck: int, channels: tuple[int, int] = (8, 16)) -> None:
        ch1, ch2 = channels
        self.conv1  = _ConvLayer(1, ch1, kernel=3, stride=2, pad=1)
        self.conv2  = _ConvLayer(ch1, ch2, kernel=3, stride=2, pad=1)
        self.enc_fc = _DenseLayer(ch2, bottleneck)
        self.dec_fc = _DenseLayer(bottleneck, ch2 * self.FEAT_H * self.FEAT_W)
        self.convt1 = _ConvTransposeLayer(ch2, ch1, kernel=4, stride=2, pad=1)
        self.convt2 = _ConvTransposeLayer(ch1, 1, kernel=4, stride=2, pad=1)
        self.bottleneck = bottleneck
        self.ch1, self.ch2 = ch1, ch2

    def count_params(self) -> int:
        """Total parameter count (weights + biases across all layers)."""
        layers = [self.conv1, self.conv2, self.enc_fc, self.dec_fc, self.convt1, self.convt2]
        return sum(l.W.size + l.b.size for l in layers)

    def _encode_batch(self, Ximg: np.ndarray) -> np.ndarray:
        """Ximg: (N,1,28,28) → latent (N,bn)."""
        h1  = np.tanh(self.conv1.forward(Ximg))
        h2  = np.tanh(self.conv2.forward(h1))
        gap = h2.mean(axis=(2, 3))
        return np.tanh(self.enc_fc.forward(gap))

    def encode(self, X: np.ndarray, batch_size: int = 256) -> np.ndarray:
        """Encoder-only forward pass, batched to control memory.

        Args:
            X: Input images (N, 784), values in [0, 1].
            batch_size: Process this many images at a time.

        Returns:
            Latent representations (N, bottleneck).
        """
        N = X.shape[0]
        out = np.empty((N, self.bottleneck), dtype=np.float32)
        for start in range(0, N, batch_size):
            end = min(start + batch_size, N)
            Xb = X[start:end].astype(np.float32).reshape(-1, 1, self.IMG_H, self.IMG_W)
            out[start:end] = self._encode_batch(Xb)
        return out

    def predict(self, X: np.ndarray, batch_size: int = 256) -> np.ndarray:
        """Full reconstruction, batched to control memory.

        Args:
            X: Input images (N, 784), values in [0, 1].
            batch_size: Process this many images at a time.

        Returns:
            Reconstructed images (N, 784), clipped to [0, 1].
        """
        N = X.shape[0]
        out = np.empty((N, self.IMG_H * self.IMG_W), dtype=np.float32)
        for start in range(0, N, batch_size):
            end = min(start + batch_size, N)
            Xb = X[start:end].astype(np.float32).reshape(-1, 1, self.IMG_H, self.IMG_W)
            z   = self._encode_batch(Xb)
            d0  = np.tanh(self.dec_fc.forward(z))
            d0r = d0.reshape(end - start, self.ch2, self.FEAT_H, self.FEAT_W)
            d1  = np.tanh(self.convt1.forward(d0r))
            d2  = self.convt2.forward(d1)
            sig = (1.0 / (1.0 + np.exp(-d2.astype(np.float64)))).astype(np.float32)
            out[start:end] = np.clip(sig.reshape(end - start, -1), 0.0, 1.0)
        return out


# ── PyTorch training model ────────────────────────────────────────────────────

class _TorchConvAE:
    """Lazy-import wrapper so torch is only imported when actually training.

    Exposes train() and to_numpy() without requiring torch at module import time.
    """

    def __init__(self, bottleneck: int, channels: tuple[int, int] = (8, 16)) -> None:
        self.bottleneck = bottleneck
        self.ch1, self.ch2 = channels
        self._module = None   # populated in _build()

    def _build(self) -> None:
        """Build the nn.Module (deferred until torch is available)."""
        import torch.nn as nn  # noqa: PLC0415

        ch1, ch2 = self.ch1, self.ch2
        bn = self.bottleneck

        class _M(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.conv1  = nn.Conv2d(1, ch1, 3, stride=2, padding=1)
                self.conv2  = nn.Conv2d(ch1, ch2, 3, stride=2, padding=1)
                self.enc_fc = nn.Linear(ch2, bn)
                self.dec_fc = nn.Linear(bn, ch2 * 7 * 7)
                self.convt1 = nn.ConvTranspose2d(ch2, ch1, 4, stride=2, padding=1)
                self.convt2 = nn.ConvTranspose2d(ch1, 1, 4, stride=2, padding=1)
                self._ch2 = ch2

            def forward(self, x):
                import torch  # noqa: PLC0415
                N = x.shape[0]
                x = x.view(N, 1, 28, 28)
                h1  = torch.tanh(self.conv1(x))
                h2  = torch.tanh(self.conv2(h1))
                gap = h2.mean(dim=(2, 3))
                z   = torch.tanh(self.enc_fc(gap))
                d0  = torch.tanh(self.dec_fc(z))
                d0r = d0.view(N, self._ch2, 7, 7)
                d1  = torch.tanh(self.convt1(d0r))
                out = torch.sigmoid(self.convt2(d1))
                return z, out.view(N, -1)

        self._module = _M()

    def train(
        self,
        X_train: np.ndarray,
        lr: float = 0.001,
        n_epochs: int = 100,
        batch_size: int = 128,
        tol: float = 1e-5,
        n_iter_no_change: int = 10,
        verbose: int = 10,
    ) -> tuple[int, float]:
        """Train with Adam + MSE loss + early stopping.

        Args:
            X_train: Training images (N, 784), values in [0, 1].
            lr: Adam learning rate.
            n_epochs: Maximum epochs.
            batch_size: Mini-batch size.
            tol: Minimum improvement to count as progress.
            n_iter_no_change: Early stopping patience.
            verbose: Print loss every N epochs (0 = silent).

        Returns:
            (n_iter, best_loss) tuple.
        """
        import torch                        # noqa: PLC0415
        import torch.optim as optim         # noqa: PLC0415

        if self._module is None:
            self._build()
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        m = self._module.to(device)

        X_t = torch.from_numpy(X_train.astype(np.float32)).to(device)
        N   = X_t.shape[0]
        opt = optim.Adam(m.parameters(), lr=lr)
        rng = np.random.default_rng(42)

        best_loss  = float("inf")
        no_improve = 0

        for epoch in range(n_epochs):
            perm        = rng.permutation(N)
            epoch_loss  = 0.0
            n_batches   = 0
            for start in range(0, N, batch_size):
                Xb = X_t[perm[start:start + batch_size]]
                opt.zero_grad()
                _, rec = m(Xb)
                loss   = ((Xb - rec) ** 2).mean()
                loss.backward()
                opt.step()
                epoch_loss += loss.item()
                n_batches  += 1
            epoch_loss /= n_batches
            if verbose and (epoch + 1) % verbose == 0:
                print(f"    epoch {epoch + 1:3d}  loss={epoch_loss:.5f}", flush=True)
            if best_loss - epoch_loss > tol:
                best_loss  = epoch_loss
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= n_iter_no_change:
                    break

        return epoch + 1, best_loss

    def to_numpy(self) -> ConvAutoencoder:
        """Export trained weights to a ConvAutoencoder for numpy inference.

        Weight conventions:
          Conv2d:          W_numpy = W_torch  (both (out_ch, in_ch, kH, kW))
          Linear:          W_numpy = W_torch.T  (pytorch: (out, in); ours: (in, out))
          ConvTranspose2d: W_numpy = W_torch  (direct copy; both implementations flip
                           the kernel before applying, so the flips cancel)

        Returns:
            ConvAutoencoder with weights copied from the trained PyTorch model.
        """
        if self._module is None:
            raise RuntimeError("Call train() before to_numpy().")
        m  = self._module.cpu()
        np_model = ConvAutoencoder(self.bottleneck, (self.ch1, self.ch2))

        def _p(t):
            return t.detach().numpy().copy()

        np_model.conv1.W  = _p(m.conv1.weight)
        np_model.conv1.b  = _p(m.conv1.bias)
        np_model.conv2.W  = _p(m.conv2.weight)
        np_model.conv2.b  = _p(m.conv2.bias)
        np_model.enc_fc.W = _p(m.enc_fc.weight).T     # transpose: (out,in) → (in,out)
        np_model.enc_fc.b = _p(m.enc_fc.bias)
        np_model.dec_fc.W = _p(m.dec_fc.weight).T
        np_model.dec_fc.b = _p(m.dec_fc.bias)
        # ConvTranspose: both pytorch and our impl flip the kernel → direct copy
        np_model.convt1.W = _p(m.convt1.weight)
        np_model.convt1.b = _p(m.convt1.bias)
        np_model.convt2.W = _p(m.convt2.weight)
        np_model.convt2.b = _p(m.convt2.bias)
        return np_model


# ── CNN train/load helper ─────────────────────────────────────────────────────

def train_or_load_cnn(
    X_train: np.ndarray,
    bottleneck: int,
    path: Path,
    channels: tuple[int, int] = (8, 16),
    n_epochs: int = 100,
    batch_size: int = 128,
    lr: float = 0.001,
    verbose: int = 10,
) -> ConvAutoencoder:
    """Return cached CNN model if available, else train with PyTorch and cache.

    Requires torch for training (first run only). Inference uses numpy only.

    Args:
        X_train: Training images (N, 784), values in [0, 1].
        bottleneck: Bottleneck dimension.
        path: Cache file path (.joblib).
        channels: (ch1, ch2) for the two conv layers.
        n_epochs: Maximum training epochs.
        batch_size: Mini-batch size.
        lr: Adam learning rate.
        verbose: Print loss every N epochs (0 = silent).

    Returns:
        Trained (or loaded) ConvAutoencoder (numpy inference object).
    """
    if path.exists():
        m = joblib.load(path)
        # Old arch had a dense decoder (no convt1/convt2); treat it as stale.
        if isinstance(m, ConvAutoencoder) and hasattr(m, "convt1"):
            print(f"  loaded:  {path.name}")
            return m
        # Stale file from old architecture — retrain
        path.unlink()
        print(f"  stale cache (old arch), retraining {path.name}...")

    try:
        import torch  # noqa: F401, PLC0415
    except ImportError as exc:
        raise ImportError(
            "PyTorch is required for training. Install with:\n"
            "  pip install torch  (or pip install torch --index-url ...)\n"
            "See requirements-dev.txt for the pinned version."
        ) from exc

    dummy = ConvAutoencoder(bottleneck, channels)
    print(f"  training {path.name} ({dummy.count_params():,} params)...", end="", flush=True)
    t0   = time.perf_counter()
    trainer = _TorchConvAE(bottleneck, channels)
    n_iter, loss = trainer.train(
        X_train, lr=lr, n_epochs=n_epochs, batch_size=batch_size, verbose=verbose
    )
    print(f" {time.perf_counter() - t0:.1f}s (n_iter={n_iter}, loss={loss:.5f})")

    np_model = trainer.to_numpy()
    joblib.dump(np_model, path)
    return np_model


# ── Self-test ─────────────────────────────────────────────────────────────────

#%% Self-test: shape and weight-transfer checks
if __name__ == "__main__":
    print("Self-test: ConvAutoencoder (numpy inference) shape checks...")
    rng = np.random.default_rng(0)
    X_dummy = rng.random((16, 784)).astype(np.float32)

    for bn in [2, 8, 16, 32]:
        m = ConvAutoencoder(bn)
        # Fill random weights so forward pass is non-trivial
        for lyr in [m.conv1, m.conv2, m.enc_fc, m.dec_fc, m.convt1, m.convt2]:
            lyr.W = (rng.random(lyr.W.shape) - 0.5).astype(np.float32) * 0.1
        z   = m.encode(X_dummy)
        rec = m.predict(X_dummy)
        assert z.shape   == (16, bn),  f"latent shape wrong: {z.shape}"
        assert rec.shape == (16, 784), f"recon shape wrong: {rec.shape}"
        assert rec.min() >= 0 and rec.max() <= 1, "recon out of [0,1]"
        print(f"  bn={bn:2d}: latent {z.shape}, recon {rec.shape}  params={m.count_params():,}")

    #%% Self-test: parameter counts
    print("\nParameter counts by bottleneck (channels=8×16):")
    for bn in [2, 4, 8, 16, 32]:
        print(f"  bottleneck={bn:2d}: {ConvAutoencoder(bn).count_params():,} params")

    #%% Self-test: PyTorch weight transfer numerical match
    print("\nPyTorch weight-transfer check (requires torch)...")
    try:
        import torch
        import torch.nn as nn

        bn_test = 8
        trainer = _TorchConvAE(bn_test)
        trainer._build()
        torch_m = trainer._module.eval()
        np_m    = trainer.to_numpy()

        X_t = torch.from_numpy(X_dummy)
        with torch.no_grad():
            z_torch, rec_torch = torch_m(X_t)
        z_np   = np_m.encode(X_dummy)
        rec_np = np_m.predict(X_dummy)

        enc_diff = float(np.abs(z_torch.numpy() - z_np).max())
        dec_diff = float(np.abs(rec_torch.numpy() - rec_np).max())
        print(f"  max encoder diff: {enc_diff:.2e}   (should be < 1e-5)")
        print(f"  max decoder diff: {dec_diff:.2e}   (should be < 1e-5)")
        assert enc_diff < 1e-4, f"encoder mismatch too large: {enc_diff}"
        assert dec_diff < 1e-4, f"decoder mismatch too large: {dec_diff}"
        print("  Weight transfer OK  ✓")
    except ImportError:
        print("  torch not available — skipping weight-transfer check")

    print("\nAll self-tests passed.")
