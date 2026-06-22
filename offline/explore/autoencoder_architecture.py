"""
Prototype the autoencoder *architecture diagram* for Panel 2 of the demo.

The interactive demo lets students pick a bottleneck size (2/4/8/16/32) and a depth
(shallow/medium). This script designs a schematic that updates with those choices and
makes three things legible at a glance:

  1. the encoder -> bottleneck -> decoder funnel (symmetric hourglass),
  2. how the bottleneck size changes the waist of the hourglass,
  3. the shallow-vs-medium trade-off (medium adds 128-wide hidden layers => far more
     parameters / capacity, at the cost of a much larger model).

Layers are drawn as bars whose height encodes the layer width on a chosen scale
(784 vs 2 is a huge range, so log scaling is the default). The goal is a diagram that
is trivial to re-implement on an HTML canvas, so everything here is plain geometry:
evenly spaced bars + connecting trapezoids.

Run:  .venv/Scripts/python offline/explore/autoencoder_architecture.py
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.patches import FancyArrowPatch, Polygon, Rectangle


# ── Configuration (change these) ─────────────────────────────────────────────

class Depth(StrEnum):
    SHALLOW = "shallow"   # 784 -> bottleneck -> 784
    MEDIUM  = "medium"    # 784 -> 128 -> bottleneck -> 128 -> 784


class HeightScale(StrEnum):
    LOG    = "log"        # best for the 784..2 range; bottleneck stays visible
    SQRT   = "sqrt"
    LINEAR = "linear"     # bottleneck collapses to a sliver - useful to show why we avoid it


BOTTLENECK:   int         = 2               # ← 2, 4, 8, 16, 32
DEPTH:        Depth       = Depth.MEDIUM     # ← Depth.SHALLOW or Depth.MEDIUM
HEIGHT_SCALE: HeightScale = HeightScale.LOG  # ← how layer width maps to bar height

N_FEATURES:   int = 784    # input/output width (28x28)
INTERMEDIATE: int = 128    # hidden-layer width for medium depth

# Bar height is mapped from layer width on a *fixed* scale (anchored to the
# smallest and largest widths that can ever appear), NOT the per-config min/max.
# This keeps the 784 and 128 bars constant across configs, so only the bottleneck
# bar changes when you switch bottleneck size - the change we want to read off.
SCALE_WMIN: int = 2          # smallest bottleneck
SCALE_WMAX: int = N_FEATURES # input/output width

# Visual params (carried over verbatim into the JS canvas implementation).
BAR_W      = 0.26          # bar thickness (x-units); gap between bars is 1.0
H_MIN      = 0.45          # bar height for the narrowest layer (the bottleneck)
H_MAX      = 4.0           # bar height for the widest layer (784)
COLOR_IO        = "#9aa7b2"   # input / output layers (neutral)
COLOR_ENCODER   = "#00662c"   # encoder side (primary design green)
COLOR_DECODER   = "#5aa17a"   # decoder side (muted green, mirrors encoder)
COLOR_BOTTLENECK = "#e08a1e"  # bottleneck highlight (warm, draws the eye to the waist)
COLOR_FLOW      = "#eef4f0"   # trapezoid fill between layers


_ROOT     = Path(__file__).resolve().parent.parent
PLOT_DIR  = _ROOT / "plots" / "autoencoder"
PLOT_DIR.mkdir(parents=True, exist_ok=True)


# ── Architecture model ───────────────────────────────────────────────────────

@dataclass
class Layer:
    """One layer in the diagram."""
    width: int     # number of units
    role: str      # "io" | "encoder" | "bottleneck" | "decoder"


def build_layers(bottleneck: int, depth: Depth) -> list[Layer]:
    """Return the ordered list of layers (input ... output) for a config."""
    if depth == Depth.SHALLOW:
        widths = [N_FEATURES, bottleneck, N_FEATURES]
    else:
        widths = [N_FEATURES, INTERMEDIATE, bottleneck, INTERMEDIATE, N_FEATURES]

    bn_idx = widths.index(bottleneck) if bottleneck not in (N_FEATURES, INTERMEDIATE) \
        else (2 if depth == Depth.MEDIUM else 1)

    layers: list[Layer] = []
    for i, w in enumerate(widths):
        if i == 0 or i == len(widths) - 1:
            role = "io"
        elif i == bn_idx:
            role = "bottleneck"
        elif i < bn_idx:
            role = "encoder"
        else:
            role = "decoder"
        layers.append(Layer(width=w, role=role))
    return layers


def n_parameters(layers: list[Layer]) -> int:
    """Total trainable params: sum over weight layers of (fan_in*fan_out + fan_out)."""
    return sum(
        layers[i].width * layers[i + 1].width + layers[i + 1].width
        for i in range(len(layers) - 1)
    )


# ── Geometry ─────────────────────────────────────────────────────────────────

def _scaled_height(width: int, scale: HeightScale) -> float:
    """Map a layer width to a bar height using the fixed SCALE_WMIN..SCALE_WMAX anchors."""
    def f(x: float) -> float:
        if scale == HeightScale.LOG:
            return math.log(x)
        if scale == HeightScale.SQRT:
            return math.sqrt(x)
        return float(x)

    lo, hi = f(SCALE_WMIN), f(SCALE_WMAX)
    t = 0.0 if hi == lo else (f(width) - lo) / (hi - lo)
    return H_MIN + t * (H_MAX - H_MIN)


def _role_color(role: str) -> str:
    return {
        "io": COLOR_IO,
        "encoder": COLOR_ENCODER,
        "decoder": COLOR_DECODER,
        "bottleneck": COLOR_BOTTLENECK,
    }[role]


# ── Drawing ──────────────────────────────────────────────────────────────────

def draw_architecture(
    ax: Axes,
    bottleneck: int,
    depth: Depth,
    scale: HeightScale = HEIGHT_SCALE,
    *,
    annotate: bool = True,
) -> None:
    """Draw the hourglass architecture diagram for one config onto `ax`."""
    layers = build_layers(bottleneck, depth)
    n = len(layers)

    # Fixed x-positions so the footprint is identical across depths: input/output
    # pinned to the edges, bottleneck in the centre. Shallow funnels the edges
    # straight to the bottleneck; medium inserts the 128-wide hidden layers.
    x_max = 4.0
    xs = [0.0, x_max / 2, x_max] if depth == Depth.SHALLOW else [0.0, 1.0, 2.0, 3.0, 4.0]
    heights = [_scaled_height(layer.width, scale) for layer in layers]
    bn_idx = next(i for i, layer in enumerate(layers) if layer.role == "bottleneck")

    # Connecting trapezoids (the funnel) - draw first so bars sit on top.
    for i in range(n - 1):
        xr = xs[i] + BAR_W / 2
        xl = xs[i + 1] - BAR_W / 2
        h0, h1 = heights[i] / 2, heights[i + 1] / 2
        ax.add_patch(Polygon(
            [(xr, h0), (xl, h1), (xl, -h1), (xr, -h0)],
            closed=True, facecolor=COLOR_FLOW, edgecolor="none", zorder=1,
        ))

    # Layer bars.
    for x, h, layer in zip(xs, heights, layers):
        ax.add_patch(Rectangle(
            (x - BAR_W / 2, -h / 2), BAR_W, h,
            facecolor=_role_color(layer.role), edgecolor="white", lw=1.0, zorder=2,
        ))
        if annotate:
            ax.text(x, h / 2 + 0.18, str(layer.width), ha="center", va="bottom",
                    fontsize=9, fontweight="bold", color=_role_color(layer.role))

    if annotate:
        # Encoder / decoder brackets along the bottom.
        y_br = -H_MAX / 2 - 0.45
        ax.annotate("", xy=(xs[0] - BAR_W / 2, y_br), xytext=(xs[bn_idx], y_br),
                    arrowprops=dict(arrowstyle="-", color=COLOR_ENCODER, lw=1.5))
        ax.annotate("", xy=(xs[bn_idx], y_br), xytext=(xs[-1] + BAR_W / 2, y_br),
                    arrowprops=dict(arrowstyle="-", color=COLOR_DECODER, lw=1.5))
        ax.text((xs[0] + xs[bn_idx]) / 2, y_br - 0.18, "Encoder",
                ha="center", va="top", fontsize=9, color=COLOR_ENCODER, fontweight="bold")
        ax.text((xs[bn_idx] + xs[-1]) / 2, y_br - 0.18, "Decoder",
                ha="center", va="top", fontsize=9, color=COLOR_DECODER, fontweight="bold")

        # Bottleneck callout.
        ax.add_patch(FancyArrowPatch(
            (xs[bn_idx], H_MAX / 2 + 0.95), (xs[bn_idx], heights[bn_idx] / 2 + 0.30),
            arrowstyle="-|>", mutation_scale=12, color=COLOR_BOTTLENECK, lw=1.5, zorder=3,
        ))
        ax.text(xs[bn_idx], H_MAX / 2 + 1.05,
                f"bottleneck = {bottleneck}\n({N_FEATURES // bottleneck}x compression)",
                ha="center", va="bottom", fontsize=9, color=COLOR_BOTTLENECK, fontweight="bold")

    ax.set_xlim(-0.8, x_max + 0.8)
    ax.set_ylim(-H_MAX / 2 - 1.3, H_MAX / 2 + 2.0)
    ax.set_aspect("equal")
    ax.axis("off")


# ── Cells ────────────────────────────────────────────────────────────────────

#%% Setup
print(f"matplotlib {plt.matplotlib.__version__}")
print(f"config: bottleneck={BOTTLENECK}  depth={DEPTH}  scale={HEIGHT_SCALE}")

#%% Build architecture + params
layers = build_layers(BOTTLENECK, DEPTH)
print("\nlayers (input -> output):")
for i, layer in enumerate(layers):
    print(f"  [{i}] width={layer.width:>4}  role={layer.role}")
print(f"\ntotal parameters: {n_parameters(layers):,}")
assert layers[0].role == "io" and layers[-1].role == "io"
assert sum(layer.role == "bottleneck" for layer in layers) == 1
assert [layer.width for layer in layers] == (
    [N_FEATURES, BOTTLENECK, N_FEATURES] if DEPTH == Depth.SHALLOW
    else [N_FEATURES, INTERMEDIATE, BOTTLENECK, INTERMEDIATE, N_FEATURES]
)

#%% Single diagram for the current config
fig, ax = plt.subplots(figsize=(8, 4.5), constrained_layout=True)
draw_architecture(ax, BOTTLENECK, DEPTH)
ax.set_title(
    f"Autoencoder · {DEPTH} · {n_parameters(layers):,} params",
    fontsize=11, color="#222",
)
out = PLOT_DIR / f"autoencoder_arch_{DEPTH}_b{BOTTLENECK:02d}_{HEIGHT_SCALE}.png"
fig.savefig(out, dpi=150)
plt.show()
plt.close(fig)
print(f"Saved: {out.name}")

#%% Sweep: how the diagram changes across bottleneck × depth
sweep_bn = [2, 8, 32]
sweep_depth = [Depth.SHALLOW, Depth.MEDIUM]
fig, axes = plt.subplots(len(sweep_depth), len(sweep_bn),
                         figsize=(4.2 * len(sweep_bn), 3.6 * len(sweep_depth)),
                         constrained_layout=True)
for r, depth in enumerate(sweep_depth):
    for c, bn in enumerate(sweep_bn):
        ax = axes[r, c]
        draw_architecture(ax, bn, depth, annotate=False)
        params = n_parameters(build_layers(bn, depth))
        ax.set_title(f"{depth} · bn={bn}\n{params:,} params", fontsize=9)
fig.suptitle("Architecture vs. bottleneck size and depth", fontsize=12)
out = PLOT_DIR / f"autoencoder_arch_sweep_{HEIGHT_SCALE}.png"
fig.savefig(out, dpi=150)
plt.show()
plt.close(fig)
print(f"Saved: {out.name}")

#%% Height-scale comparison (why log is the default)
fig, axes = plt.subplots(1, 3, figsize=(13, 3.6), constrained_layout=True)
for ax, scale in zip(axes, [HeightScale.LINEAR, HeightScale.SQRT, HeightScale.LOG]):
    draw_architecture(ax, BOTTLENECK, Depth.MEDIUM, scale, annotate=False)
    ax.set_title(f"scale = {scale}", fontsize=10)
fig.suptitle(
    f"Bar-height scaling (bottleneck={BOTTLENECK}): linear hides the waist, log keeps it readable",
    fontsize=11,
)
out = PLOT_DIR / "autoencoder_arch_scale_compare.png"
fig.savefig(out, dpi=150)
plt.show()
plt.close(fig)
print(f"Saved: {out.name}")

#%% Parameter trade-off: shallow vs medium across bottleneck sizes
all_bn = [2, 4, 8, 16, 32]
shallow_p = [n_parameters(build_layers(bn, Depth.SHALLOW)) for bn in all_bn]
medium_p  = [n_parameters(build_layers(bn, Depth.MEDIUM)) for bn in all_bn]
print("\nparameter counts:")
for bn, sp, mp in zip(all_bn, shallow_p, medium_p):
    print(f"  bn={bn:>2}: shallow={sp:>8,}  medium={mp:>8,}  ({mp / sp:.1f}x)")

fig, ax = plt.subplots(figsize=(6.5, 4), constrained_layout=True)
x = range(len(all_bn))
ax.bar([i - 0.2 for i in x], shallow_p, width=0.4, label="Shallow", color=COLOR_ENCODER)
ax.bar([i + 0.2 for i in x], medium_p, width=0.4, label="Medium", color=COLOR_DECODER)
ax.set_xticks(list(x))
ax.set_xticklabels(all_bn)
ax.set_xlabel("Bottleneck size")
ax.set_ylabel("Trainable parameters")
ax.set_title("Capacity trade-off: medium adds two 128-wide layers")
ax.legend()
ax.grid(True, axis="y", alpha=0.3)
out = PLOT_DIR / "autoencoder_arch_params.png"
fig.savefig(out, dpi=150)
plt.show()
plt.close(fig)
print(f"Saved: {out.name}")
