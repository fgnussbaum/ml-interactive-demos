"""
Anomaly Detection proto script.

Teaches how z-score and Isolation Forest compare on six structurally distinct
1-D datasets: unimodal, bimodal (dead-zone), cyclic batch process, right-skewed
(log-normal), drifting baseline, and contaminated training. Reproduces the
training scatter, score distributions, hold-out evaluation, and threshold
optimizer panels from the interactive demo.

Run:  .venv/Scripts/python plain-scripts/anomaly_detection.py
"""
from __future__ import annotations

from enum import StrEnum
from pathlib import Path

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.metrics import f1_score, precision_score, recall_score

# ── Setup ─────────────────────────────────────────────────────────────────────
#%% Setup

PLOTS = Path("plots/anomaly_detection/")
PLOTS.mkdir(parents=True, exist_ok=True)

TRAIN_COLOR = "#1f77b4"
FLAG_COLOR  = "#e45756"
TEST_COLOR  = "#ff7f0e"

Z_THRESHOLD  = 2.5   # default σ cutoff (matches demo slider default)
IF_PERCENTILE = 95   # default IF percentile threshold (matches demo default)

print(f"plots → {PLOTS.resolve()}")


# ── Scenario selection ────────────────────────────────────────────────────────
#%% Scenario selection


class Scenario(StrEnum):
    UNIMODAL     = "unimodal"      # single Gaussian; both detectors agree
    BIMODAL      = "bimodal"       # two modes; dead-zone defeats z-score
    CYCLIC       = "cyclic"        # sine-wave process; wide σ makes z-score permissive
    SKEWED       = "skewed"        # log-normal; z-score flags legitimate tail values
    DRIFTING     = "drifting"      # concept drift; both detectors raise FP alarms
    CONTAMINATED = "contaminated"  # anomalies secretly in training; miscalibrates both


SCENARIO = Scenario.UNIMODAL   # ← change only this line


# ── Scenario parameters ───────────────────────────────────────────────────────
#%% Scenario parameters

# ─ Unimodal ─
UNI_MEAN, UNI_STD = 0.30, 0.05

# ─ Bimodal ─
BI_LOW_MEAN, BI_HIGH_MEAN = 0.22, 0.62
BI_MODE_STD = 0.04

# ─ Cyclic (sinusoidal batch process) ─
CYC_CENTER    = 0.50
CYC_AMPLITUDE = 0.20   # half-amplitude; cycle sweeps [0.30, 0.70]
CYC_NOISE_STD = 0.018  # within-cycle Gaussian noise
CYC_PERIOD    = 25     # samples per full sine cycle

# ─ Skewed (log-normal API response times) ─
SKEW_LOG_MU    = -1.20  # median ≈ exp(-1.2) ≈ 0.30
SKEW_LOG_SIGMA =  0.35  # moderate right tail; 99.9th pct ≈ 0.89

# ─ Drifting baseline ─
DRIFT_TRAIN_MEAN = 0.30
DRIFT_TEST_END   = 0.55  # mean shifts here by sample 100
DRIFT_STD        = 0.04

# ─ Contaminated training ─
CONTAM_FRAC     = 0.10   # fraction of anomalies secretly mixed into training
CONTAM_ANOM_LOW = 0.70
CONTAM_ANOM_HIGH = 0.90


# ── Helpers ───────────────────────────────────────────────────────────────────
#%% Helpers


def _fit_scenario(
    train: np.ndarray,
    test_x: np.ndarray,
    test_labels: np.ndarray,
) -> dict:
    """Fit z-score and IF on train; return all scores needed for plotting.

    Args:
        train: 1-D training values (assumed all-normal in 4/6 scenarios).
        test_x: 1-D test values.
        test_labels: 0/1 ground-truth labels for test (1 = anomaly).

    Returns:
        Dict with train/test data, z-score stats, and IF scores/threshold.
    """
    mean = float(train.mean())
    std  = float(train.std())

    if_model = IsolationForest(n_estimators=100, contamination=0.05, random_state=42)
    if_model.fit(train.reshape(-1, 1))
    if_train  = -if_model.score_samples(train.reshape(-1, 1))
    if_test   = -if_model.score_samples(test_x.reshape(-1, 1))
    if_thresh = float(np.percentile(if_train, IF_PERCENTILE))

    return dict(
        train=train, mean=mean, std=std,
        z_train=np.abs(train - mean) / std,
        if_train=if_train, if_thresh=if_thresh,
        test_x=test_x, test_labels=test_labels,
        z_test=np.abs(test_x - mean) / std,
        if_test=if_test,
        if_model=if_model,
    )


def _metrics(
    scores: np.ndarray,
    threshold: float,
    labels: np.ndarray,
) -> tuple[float, float, float]:
    """Return (precision, recall, F1) at a given threshold.

    Args:
        scores: 1-D anomaly scores.
        threshold: Flag if score > threshold.
        labels: 0/1 ground-truth labels.

    Returns:
        (precision, recall, f1)
    """
    preds = (scores > threshold).astype(int)
    return (
        float(precision_score(labels, preds, zero_division=0)),
        float(recall_score(labels, preds, zero_division=0)),
        float(f1_score(labels, preds, zero_division=0)),
    )


def _rolling_mean(arr: np.ndarray, w: int) -> np.ndarray:
    """Rolling mean with half-window w//2, matching the demo's rollingMean.

    Args:
        arr: 1-D input array.
        w: Full window size.

    Returns:
        Smoothed array of same length.
    """
    half = w // 2
    out = np.empty_like(arr)
    for i in range(len(arr)):
        s = max(0, i - half)
        e = min(len(arr), i + half + 1)
        out[i] = arr[s:e].mean()
    return out


# ── Scenario builders ─────────────────────────────────────────────────────────
#%% Scenario builders


def _build_unimodal() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Single Gaussian mode (server latency). Both detectors catch extreme spikes."""
    rng = np.random.default_rng(42)
    train = rng.normal(UNI_MEAN, UNI_STD, 400)
    test_x = rng.normal(UNI_MEAN, UNI_STD, 100)
    test_labels = np.zeros(100, dtype=int)
    for idx, val in [(15, 0.72), (16, 0.74), (17, 0.72), (35, 0.68), (36, 0.70)]:
        test_x[idx] = val
        test_labels[idx] = 1
    return train, test_x, test_labels


def _build_bimodal() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Two operating modes (low-load / high-load). Dead-zone values between modes
    defeat z-score; IF catches them because they are isolated from both clusters."""
    rng = np.random.default_rng(43)
    n_low, n_high = 200, 200
    low  = rng.normal(BI_LOW_MEAN,  BI_MODE_STD, n_low)
    high = rng.normal(BI_HIGH_MEAN, BI_MODE_STD, n_high)
    train = np.empty(400)
    low_pos = rng.choice(400, n_low, replace=False)
    hi_mask = np.ones(400, dtype=bool)
    hi_mask[low_pos] = False
    train[low_pos]  = low
    train[hi_mask]  = high
    train = np.clip(train, 0.0, 0.85)

    normal_slots = [i for i in range(100) if i not in (15, 16, 17, 35, 36)]
    t_low  = rng.normal(BI_LOW_MEAN,  BI_MODE_STD, 48)
    t_high = rng.normal(BI_HIGH_MEAN, BI_MODE_STD, 47)
    normals = np.clip(np.concatenate([t_low, t_high]), 0.0, 0.85)
    rng.shuffle(normals)

    test_x = np.empty(100)
    test_labels = np.zeros(100, dtype=int)
    test_x[normal_slots] = normals[: len(normal_slots)]
    for idx, val in [(15, 0.97), (16, 0.98), (17, 0.97)]:  # extreme — both catch
        test_x[idx] = val
        test_labels[idx] = 1
    for idx, val in [(35, 0.40), (36, 0.41)]:               # dead-zone — IF only
        test_x[idx] = val
        test_labels[idx] = 1
    return train, test_x, test_labels


def _build_cyclic() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sinusoidal batch process (e.g. furnace temperature, reactor pressure).

    The natural sine variation inflates σ → z-score threshold band too wide →
    misses values just outside the cycle top. IF learns the arcsine-like value
    distribution (denser at extremes, sparser at the zero-crossing) and flags
    truly isolated values above the cycle maximum.

    Anomaly design:
      - indices 10, 11, 50 @ 0.77–0.79: above cycle max (~0.72), within z bound → IF only
      - indices 75, 76   @ 0.93–0.94:   extreme spikes → both detectors
    """
    rng = np.random.default_rng(7)
    t_tr = np.arange(400)
    train = (CYC_CENTER
             + CYC_AMPLITUDE * np.sin(2 * np.pi * t_tr / CYC_PERIOD)
             + rng.normal(0, CYC_NOISE_STD, 400))
    train = np.clip(train, 0.0, 1.0)

    t_te = np.arange(100)
    test_x = (CYC_CENTER
              + CYC_AMPLITUDE * np.sin(2 * np.pi * t_te / CYC_PERIOD)
              + rng.normal(0, CYC_NOISE_STD, 100))
    test_x = np.clip(test_x, 0.0, 1.0)
    test_labels = np.zeros(100, dtype=int)

    for idx, val in [(10, 0.78), (11, 0.79), (50, 0.77)]:   # within z bound, outside cycle
        test_x[idx] = val
        test_labels[idx] = 1
    for idx, val in [(75, 0.94), (76, 0.93)]:                # extreme — both catch
        test_x[idx] = val
        test_labels[idx] = 1
    return train, test_x, test_labels


def _build_skewed() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Log-normal API response times. Most values small; legitimate long tail.

    z-score's Gaussian assumption causes it to flag healthy slow responses (FP)
    because the tail inflates σ. IF is density-based and handles skew naturally.

    lognormal(-1.2, 0.35): median ≈ 0.30, mean ≈ 0.32, std ≈ 0.116
    z-score upper bound @ 2.5σ ≈ 0.61 → flags legitimate tail above that.
    99.9th pct ≈ 0.89; anomalies set to 1.15–1.25 (truly isolated).
    """
    rng = np.random.default_rng(99)
    train  = np.clip(rng.lognormal(SKEW_LOG_MU, SKEW_LOG_SIGMA, 400), 0.0, 1.5)
    test_x = np.clip(rng.lognormal(SKEW_LOG_MU, SKEW_LOG_SIGMA, 100), 0.0, 1.5)
    test_labels = np.zeros(100, dtype=int)
    for idx, val in [(5, 1.15), (6, 1.20), (40, 1.18), (70, 1.22), (71, 1.25)]:
        test_x[idx] = val
        test_labels[idx] = 1
    return train, test_x, test_labels


def _build_drifting() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Concept drift: test distribution slowly shifts from train mean to a higher mean.

    Both detectors raise FP alarms as drift accumulates because they were calibrated
    on the original distribution. Neither can distinguish 'distribution shifted' from
    'point anomaly'. True anomalies (clear spikes) are marked in the test set.
    """
    rng = np.random.default_rng(55)
    train  = rng.normal(DRIFT_TRAIN_MEAN, DRIFT_STD, 400)
    drift  = np.linspace(DRIFT_TRAIN_MEAN, DRIFT_TEST_END, 100)
    test_x = drift + rng.normal(0, DRIFT_STD, 100)
    test_labels = np.zeros(100, dtype=int)
    # True point anomalies: spikes clearly above the local drift level
    for idx, val in [(20, 0.58), (21, 0.60), (80, 0.85), (81, 0.87), (82, 0.86)]:
        test_x[idx] = val
        test_labels[idx] = 1
    return train, test_x, test_labels


def _build_contaminated() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Anomalies secretly mixed into training (~10%).

    Contaminated training inflates std → z-score threshold band too wide → misses
    real test anomalies. IsolationForest uses contamination=0.05 (half the true rate),
    so its IF threshold is set too loosely, further degrading performance.
    Test set matches the unimodal scenario for a clean comparison.
    """
    rng = np.random.default_rng(77)
    n_total  = 400
    n_contam = int(n_total * CONTAM_FRAC)
    n_normal = n_total - n_contam

    normal_part = rng.normal(UNI_MEAN, UNI_STD, n_normal)
    contam_part = rng.uniform(CONTAM_ANOM_LOW, CONTAM_ANOM_HIGH, n_contam)

    contam_idx = rng.choice(n_total, n_contam, replace=False)
    normal_idx = np.setdiff1d(np.arange(n_total), contam_idx)
    train = np.empty(n_total)
    train[normal_idx] = normal_part
    train[contam_idx] = contam_part

    test_x = rng.normal(UNI_MEAN, UNI_STD, 100)
    test_labels = np.zeros(100, dtype=int)
    for idx, val in [(15, 0.72), (16, 0.74), (17, 0.72), (35, 0.68), (36, 0.70)]:
        test_x[idx] = val
        test_labels[idx] = 1
    return train, test_x, test_labels


_BUILDERS = {
    Scenario.UNIMODAL:     _build_unimodal,
    Scenario.BIMODAL:      _build_bimodal,
    Scenario.CYCLIC:       _build_cyclic,
    Scenario.SKEWED:       _build_skewed,
    Scenario.DRIFTING:     _build_drifting,
    Scenario.CONTAMINATED: _build_contaminated,
}

# sanity smoke-test
for _sc, _fn in _BUILDERS.items():
    _tr, _te, _la = _fn()
    assert _tr.ndim == 1 and _te.ndim == 1, f"{_sc}: expected 1-D arrays"
    assert _la.sum() > 0, f"{_sc}: no anomalies in test set"
    print(f"  {_sc:14s}: train={len(_tr)}  test={len(_te)}  anomalies={_la.sum()}")

print("All builders OK")


# ── Generate data for selected SCENARIO ───────────────────────────────────────
#%% Generate data

train, test_x, test_labels = _BUILDERS[SCENARIO]()
print(
    f"SCENARIO={SCENARIO}  |  train={len(train)}"
    f"  mean={train.mean():.3f}  std={train.std():.3f}"
    f"  anomalies={test_labels.sum()}"
)


# ── Fit ───────────────────────────────────────────────────────────────────────
#%% Fit

d = _fit_scenario(train, test_x, test_labels)
print(
    f"  z-score bounds: [{d['mean'] - Z_THRESHOLD * d['std']:.3f},"
    f" {d['mean'] + Z_THRESHOLD * d['std']:.3f}]"
    f"  IF threshold: {d['if_thresh']:.4f}"
)


# ── Plot: Panel 1 — Statistical Baseline ──────────────────────────────────────
#%% Plot: Statistical Baseline


def plot_baseline(d: dict, scenario: str) -> None:
    """Training scatter with z-score threshold bounds + distribution histogram.

    Matches demo Panel 1: left scatter shows training points colored by z-flag;
    right histogram shows distribution shape with threshold as vertical dashed lines.

    Args:
        d: Output of _fit_scenario.
        scenario: Scenario slug for title and filename.
    """
    train  = d["train"]
    mean, std = d["mean"], d["std"]
    upper  = mean + Z_THRESHOLD * std
    lower  = mean - Z_THRESHOLD * std
    colors = [FLAG_COLOR if z > Z_THRESHOLD else TRAIN_COLOR for z in d["z_train"]]
    n_flagged = sum(z > Z_THRESHOLD for z in d["z_train"])

    fig, (ax_sc, ax_hi) = plt.subplots(1, 2, figsize=(12, 4), constrained_layout=True)

    ax_sc.scatter(range(len(train)), train, c=colors, s=6, alpha=0.75, linewidths=0)
    ax_sc.axhline(upper, color=FLAG_COLOR, lw=1.5, ls="--", label=f"+{Z_THRESHOLD}σ")
    ax_sc.axhline(lower, color=FLAG_COLOR, lw=1.5, ls="--", label=f"−{Z_THRESHOLD}σ")
    ax_sc.axhline(mean, color="#999", lw=0.8, ls=":")
    ax_sc.set_xlabel("Index"); ax_sc.set_ylabel("Value (norm.)")
    ax_sc.set_title(f"Training data — z={Z_THRESHOLD}σ  ({n_flagged} flagged on train)")
    ax_sc.legend(fontsize=8)

    ax_hi.hist(train, bins=60, color=TRAIN_COLOR, alpha=0.7, edgecolor="none")
    ax_hi.axvline(upper, color=FLAG_COLOR, lw=1.5, ls="--", label=f"+{Z_THRESHOLD}σ")
    ax_hi.axvline(lower, color=FLAG_COLOR, lw=1.5, ls="--", label=f"−{Z_THRESHOLD}σ")
    ax_hi.axvline(mean, color="#999", lw=0.8, ls=":")
    ax_hi.set_xlabel("Value (norm.)"); ax_hi.set_ylabel("Count")
    ax_hi.set_title("Training distribution")
    ax_hi.legend(fontsize=8)

    fig.suptitle(f"Panel 1 · Statistical Baseline — {scenario}", fontsize=12, fontweight="bold")
    out = PLOTS / f"anomaly_{scenario}_baseline.png"
    fig.savefig(out, dpi=150)
    plt.show()
    plt.close(fig)
    print(f"Saved: {out}  |  flagged on training: {n_flagged}/{len(train)}")


plot_baseline(d, SCENARIO)


# ── Plot: Panel 2 — Isolation Forest ─────────────────────────────────────────
#%% Plot: Isolation Forest


def plot_if_scores(d: dict, scenario: str) -> None:
    """Training scatter colored by IF flag + IF score distribution histogram.

    Matches demo Panel 2: left scatter shows training values (flagged in red);
    right histogram shows IF score distribution with 95th-percentile threshold.

    Args:
        d: Output of _fit_scenario.
        scenario: Scenario slug for title and filename.
    """
    train     = d["train"]
    if_train  = d["if_train"]
    if_thresh = d["if_thresh"]
    colors    = [FLAG_COLOR if s > if_thresh else TRAIN_COLOR for s in if_train]
    n_flagged = sum(s > if_thresh for s in if_train)

    fig, (ax_sc, ax_hi) = plt.subplots(1, 2, figsize=(12, 4), constrained_layout=True)

    ax_sc.scatter(range(len(train)), train, c=colors, s=6, alpha=0.85, linewidths=0)
    ax_sc.set_xlabel("Index"); ax_sc.set_ylabel("Value (norm.)")
    ax_sc.set_title(f"Training data — IF flag  ({n_flagged} flagged on train)")

    ax_hi.hist(if_train, bins=60, color=TRAIN_COLOR, alpha=0.7, edgecolor="none")
    ax_hi.axvline(if_thresh, color=FLAG_COLOR, lw=1.5, ls="--",
                  label=f"p{IF_PERCENTILE} = {if_thresh:.4f}")
    ax_hi.set_xlabel("IF anomaly score"); ax_hi.set_ylabel("Count")
    ax_hi.set_title(f"IF score distribution — threshold = {if_thresh:.4f}")
    ax_hi.legend(fontsize=8)

    fig.suptitle(f"Panel 2 · Isolation Forest — {scenario}", fontsize=12, fontweight="bold")
    out = PLOTS / f"anomaly_{scenario}_if.png"
    fig.savefig(out, dpi=150)
    plt.show()
    plt.close(fig)
    print(f"Saved: {out}  |  IF flagged on training: {n_flagged}/{len(train)}")


plot_if_scores(d, SCENARIO)


# ── Plot: Panel 3 — Hold-Out Evaluation ──────────────────────────────────────
#%% Plot: Hold-Out Evaluation


def plot_evaluation(d: dict, scenario: str) -> None:
    """Three-subplot evaluation figure matching demo Panel 3 ('Reveal test data').

    Top subplot: train + test scatter (test colored by z-score flag).
    Middle: |z| bar scores with rolling mean and threshold line.
    Bottom: IF bar scores with rolling mean and threshold line.
    Red shading marks true anomaly regions. Right panel: metrics table.

    Args:
        d: Output of _fit_scenario.
        scenario: Scenario slug for title and filename.
    """
    train      = d["train"]
    test_x     = d["test_x"]
    labels     = d["test_labels"]
    mean, std  = d["mean"], d["std"]
    if_thresh  = d["if_thresh"]

    n_tr = len(train)
    n_te = len(test_x)
    xs_tr  = np.arange(n_tr)
    xs_te  = np.arange(n_tr, n_tr + n_te)
    xs_all = np.arange(n_tr + n_te)

    all_z  = np.concatenate([d["z_train"], d["z_test"]])
    all_if = np.concatenate([d["if_train"], d["if_test"]])

    z_bar_colors = (
        [TRAIN_COLOR] * n_tr
        + [FLAG_COLOR if z > Z_THRESHOLD else TEST_COLOR for z in d["z_test"]]
    )
    if_bar_colors = (
        [TRAIN_COLOR] * n_tr
        + [FLAG_COLOR if s > if_thresh else TEST_COLOR for s in d["if_test"]]
    )
    test_scatter_colors = [
        FLAG_COLOR if z > Z_THRESHOLD else TEST_COLOR for z in d["z_test"]
    ]

    def _shade_anomalies(ax: plt.Axes) -> None:
        """Draw red shading over true anomaly index runs."""
        in_run = False
        start  = 0
        for i, lbl in enumerate(labels):
            if lbl == 1 and not in_run:
                in_run = True; start = i
            elif lbl == 0 and in_run:
                ax.axvspan(n_tr + start - 0.5, n_tr + i - 0.5,
                           color="red", alpha=0.12, zorder=0)
                in_run = False
        if in_run:
            ax.axvspan(n_tr + start - 0.5, n_tr + n_te - 0.5,
                       color="red", alpha=0.12, zorder=0)

    fig = plt.figure(figsize=(12, 9), constrained_layout=True)
    gs  = gridspec.GridSpec(3, 1, figure=fig, height_ratios=[3, 1.2, 1.2])
    ax_main = fig.add_subplot(gs[0])
    ax_z    = fig.add_subplot(gs[1], sharex=ax_main)
    ax_if   = fig.add_subplot(gs[2], sharex=ax_main)

    # top: scatter
    ax_main.scatter(xs_tr, train, s=5, alpha=0.4, color=TRAIN_COLOR, label="Training")
    ax_main.scatter(xs_te, test_x, c=test_scatter_colors, s=9, alpha=0.9,
                    label="Test (red = z-flagged)")
    ax_main.axvline(n_tr - 0.5, color="#bbb", lw=1, ls=":")
    ax_main.axhline(mean + Z_THRESHOLD * std, color=FLAG_COLOR, lw=1, ls="--", alpha=0.5)
    ax_main.axhline(mean - Z_THRESHOLD * std, color=FLAG_COLOR, lw=1, ls="--", alpha=0.5)
    _shade_anomalies(ax_main)
    ax_main.set_ylabel("Value (norm.)")
    ax_main.legend(fontsize=8, loc="upper left")
    plt.setp(ax_main.get_xticklabels(), visible=False)

    # middle: |z| scores
    ax_z.bar(xs_all, all_z, color=z_bar_colors, alpha=0.4, width=1, linewidth=0)
    ax_z.plot(xs_all, _rolling_mean(all_z, 7), color="#333", lw=1.5)
    ax_z.axhline(Z_THRESHOLD, color=FLAG_COLOR, lw=1.2, ls="--")
    ax_z.axvline(n_tr - 0.5, color="#bbb", lw=1, ls=":")
    _shade_anomalies(ax_z)
    ax_z.set_ylabel("|z|"); ax_z.set_ylim(bottom=0)
    plt.setp(ax_z.get_xticklabels(), visible=False)

    # bottom: IF scores
    ax_if.bar(xs_all, all_if, color=if_bar_colors, alpha=0.4, width=1, linewidth=0)
    ax_if.plot(xs_all, _rolling_mean(all_if, 7), color="#333", lw=1.5)
    ax_if.axhline(if_thresh, color=FLAG_COLOR, lw=1.2, ls="--")
    ax_if.axvline(n_tr - 0.5, color="#bbb", lw=1, ls=":")
    _shade_anomalies(ax_if)
    ax_if.set_ylabel("IF score"); ax_if.set_ylim(bottom=0)
    ax_if.set_xlabel("Index")

    zp, zr, zf = _metrics(d["z_test"], Z_THRESHOLD, labels)
    ip, ir, if_ = _metrics(d["if_test"], if_thresh, labels)

    fig.suptitle(f"Panel 3 · Hold-Out Evaluation — {scenario}",
                 fontsize=12, fontweight="bold")
    out = PLOTS / f"anomaly_{scenario}_eval.png"
    fig.savefig(out, dpi=150)
    plt.show()
    plt.close(fig)
    print(
        f"Saved: {out}"
        f"  |  Z:  P={zp:.2f} R={zr:.2f} F1={zf:.2f}"
        f"  |  IF: P={ip:.2f} R={ir:.2f} F1={if_:.2f}"
    )


plot_evaluation(d, SCENARIO)


# ── Plot: Panel 4 — Threshold Optimizer ──────────────────────────────────────
#%% Plot: Threshold Optimizer


def plot_threshold_optimizer(d: dict, scenario: str) -> None:
    """Precision, Recall, F1 vs threshold for both detectors — demo Panel 4.

    Left: sweep z-score threshold from 1.0σ to 4.0σ.
    Right: sweep IF percentile threshold from p75 to p99.
    Dashed red = current threshold; dotted blue = best F1.

    Args:
        d: Output of _fit_scenario.
        scenario: Scenario slug for title and filename.
    """
    labels = d["test_labels"]

    z_steps  = np.arange(1.0, 4.01, 0.1)
    z_prec, z_rec, z_f1 = [], [], []
    for z in z_steps:
        p, r, f = _metrics(d["z_test"], z, labels)
        z_prec.append(p); z_rec.append(r); z_f1.append(f)
    best_z = z_steps[int(np.argmax(z_f1))]

    pct_steps  = np.arange(75, 100, dtype=float)
    if_prec, if_rec, if_f1 = [], [], []
    for pct in pct_steps:
        thr = float(np.percentile(d["if_train"], pct))
        p, r, f = _metrics(d["if_test"], thr, labels)
        if_prec.append(p); if_rec.append(r); if_f1.append(f)
    best_pct = pct_steps[int(np.argmax(if_f1))]

    fig, (ax_z, ax_if) = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)

    for ax, steps, prec, rec, f1, cur, best, xlabel, cur_lbl, best_lbl in [
        (ax_z,  z_steps,   z_prec,  z_rec,  z_f1,
         Z_THRESHOLD, best_z, "Z threshold (σ)",        f"{Z_THRESHOLD}σ",    f"{best_z:.1f}σ"),
        (ax_if, pct_steps, if_prec, if_rec, if_f1,
         IF_PERCENTILE, best_pct, "IF percentile", f"p{IF_PERCENTILE}", f"p{best_pct:.0f}"),
    ]:
        ax.plot(steps, prec, color="#54a24b", lw=1.8, label="Precision")
        ax.plot(steps, rec,  color="#f58518", lw=1.8, label="Recall")
        ax.plot(steps, f1,   color="#4c78a8", lw=2.5, label="F1")
        ax.axvline(cur,  color=FLAG_COLOR, lw=1.5, ls="--", label=f"Current ({cur_lbl})")
        ax.axvline(best, color="#4c78a8",   lw=1.2, ls=":",  label=f"Best F1 ({best_lbl})")
        ax.set_ylim(-0.05, 1.05)
        ax.set_xlabel(xlabel); ax.set_ylabel("Score")
        ax.legend(fontsize=8, loc="lower left")

    ax_z.set_title("Z-score")
    ax_if.set_title("Isolation Forest")
    fig.suptitle(f"Panel 4 · Threshold Optimizer — {scenario}",
                 fontsize=12, fontweight="bold")
    out = PLOTS / f"anomaly_{scenario}_optimizer.png"
    fig.savefig(out, dpi=150)
    plt.show()
    plt.close(fig)
    print(
        f"Saved: {out}"
        f"  |  best Z={best_z:.1f}σ (F1={max(z_f1):.2f})"
        f"  |  best IF=p{best_pct:.0f} (F1={max(if_f1):.2f})"
    )


plot_threshold_optimizer(d, SCENARIO)


# ── All scenarios ─────────────────────────────────────────────────────────────
#%% All scenarios

# print("\n── Running all scenarios ──")
# for sc in Scenario:
#     _tr, _te, _la = _BUILDERS[sc]()
#     _d = _fit_scenario(_tr, _te, _la)
#     plot_baseline(_d, sc)
#     plot_if_scores(_d, sc)
#     plot_evaluation(_d, sc)
#     plot_threshold_optimizer(_d, sc)
#     print()
