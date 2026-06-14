from __future__ import annotations

from itertools import combinations
from math import factorial
from typing import Any

import numpy as np
from sklearn.datasets import fetch_california_housing
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import train_test_split

FEATURES = ["MedInc", "HouseAge", "AveRooms", "Latitude"]
N = len(FEATURES)
T = 100  # model outputs $100K units; multiply for $K

SAMPLES: dict[str, dict] = {
    "Bay Area tech": {
        "idx": 16171,
        "desc": "Max income, Bay Area: income tells the whole story",
    },
    "Coastal SoCal": {
        "idx": 10753,
        "desc": "Average income, San Diego coast: location beats income",
    },
    "Rural NorCal": {
        "idx": 2538,
        "desc": "Very poor, rural, old: income contribution sign flips",
    },
    "Old Bay Area": {
        "idx": 107,
        "desc": "Below-average income, old stock, Bay Area: income is the only 'drag'",
    },
}

SCATTER_N = 2000
SUMMARY_N = 200  # background sample size for the global SHAP distribution


# ── Precompute everything at import time ────────────────────────────────────

def _build() -> dict[str, Any]:
    housing = fetch_california_housing(as_frame=True)
    X_all = housing.frame[FEATURES].values
    y_all = housing.frame["MedHouseVal"].values  # $100K units

    X_train, X_test, y_train, _ = train_test_split(
        X_all, y_all, test_size=0.2, random_state=42
    )
    model = GradientBoostingRegressor(
        n_estimators=300, max_depth=4, learning_rate=0.05, random_state=42
    )
    model.fit(X_train, y_train)

    means: np.ndarray = X_train.mean(axis=0)
    baseline = float(model.predict(means.reshape(1, -1))[0]) * T

    def _w(s: int) -> float:
        return factorial(s) * factorial(N - s - 1) / factorial(N)

    def _pred_coal(x: np.ndarray, mask: int) -> float:
        xm = means.copy()
        for j in range(N):
            if mask & (1 << j):
                xm[j] = x[j]
        return float(model.predict(xm.reshape(1, -1))[0]) * T

    def _shap(x: np.ndarray) -> list[float]:
        preds = [_pred_coal(x, mask) for mask in range(2 ** N)]
        sv = [0.0] * N
        for i in range(N):
            for mask in range(2 ** N):
                if mask & (1 << i):
                    continue
                s = bin(mask).count("1")
                sv[i] += _w(s) * (preds[mask | (1 << i)] - preds[mask])
        return [round(v, 1) for v in sv]

    def _coalition_table(x: np.ndarray, fi: int) -> list[dict]:
        others = [j for j in range(N) if j != fi]
        rows = []
        for r in range(N):
            for subset in combinations(others, r):
                mask_wo = sum(1 << j for j in subset)
                wo = _pred_coal(x, mask_wo)
                wi = _pred_coal(x, mask_wo | (1 << fi))
                rows.append({
                    "coalition": (
                        "{" + ", ".join(FEATURES[j] for j in sorted(subset)) + "}"
                        if subset else "none"
                    ),
                    "pred_without": round(wo, 1),
                    "pred_with": round(wi, 1),
                    "marginal": round(wi - wo, 1),
                    "weight": round(_w(r), 4),
                })
        return rows

    # Scatter data
    rng = np.random.default_rng(42)
    sc_idx = rng.choice(len(X_all), size=SCATTER_N, replace=False)
    X_sc = X_all[sc_idx]
    y_sc = y_all[sc_idx] * T  # $K

    # Trend lines: 20-bin means per feature, extended to actual data edges
    trend = []
    for fi in range(N):
        ord_f = np.argsort(X_sc[:, fi])
        xs, ys = X_sc[ord_f, fi], y_sc[ord_f]
        b = len(xs) // 20
        edge = max(1, b // 4)
        bin_x = [round(float(xs[i * b:(i + 1) * b].mean()), 3) for i in range(20)]
        bin_y = [round(float(ys[i * b:(i + 1) * b].mean()), 1) for i in range(20)]
        trend.append({
            "x": [round(float(xs[0]), 3)] + bin_x + [round(float(xs[-1]), 3)],
            "y": [round(float(ys[:edge].mean()), 1)] + bin_y + [round(float(ys[-edge:].mean()), 1)],
        })

    scatter = {
        "x": [X_sc[:, i].round(3).tolist() for i in range(N)],
        "y": y_sc.round(1).tolist(),
        "trend": trend,
    }

    # Per-sample data
    samples_out: dict[str, Any] = {}
    for name, meta in SAMPLES.items():
        x = X_all[meta["idx"]]
        sv = _shap(x)
        pred = round(float(model.predict(x.reshape(1, -1))[0]) * T, 1)
        actual = round(float(y_all[meta["idx"]]) * T, 1)

        samples_out[name] = {
            "desc": meta["desc"],
            "feature_values": [round(float(v), 2) for v in x],
            "prediction": pred,
            "actual_price": actual,
            "shap_values": sv,
            "coalition_tables": {
                str(fi): _coalition_table(x, fi) for fi in range(N)
            },
        }

    # Global SHAP distribution: SHAP values for a background sample of houses
    rng_summary = np.random.default_rng(1)
    summary_idx = rng_summary.choice(len(X_test), size=SUMMARY_N, replace=False)
    X_summary = X_test[summary_idx]
    shap_summary = np.array([_shap(x) for x in X_summary])  # (SUMMARY_N, N), $K
    mean_abs_shap = np.abs(shap_summary).mean(axis=0)

    summary = {
        "n": SUMMARY_N,
        "shap_values": shap_summary.round(1).tolist(),
        "feature_values": X_summary.round(3).tolist(),
        "mean_abs_shap": mean_abs_shap.round(2).tolist(),
    }

    return {
        "features": FEATURES,
        "feature_means": means.round(3).tolist(),
        "baseline": round(baseline, 1),
        "feature_importances": model.feature_importances_.round(4).tolist(),
        "scatter": scatter,
        "samples": samples_out,
        "summary": summary,
    }


_DATA: dict[str, Any] = _build()


def get_init() -> dict[str, Any]:
    return _DATA
