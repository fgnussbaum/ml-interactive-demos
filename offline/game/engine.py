"""
ML engine for the Model Progression game.

Loads data, runs CV training (cached by model + cost params), computes metrics
on demand from cached predictions, and evaluates on a held-out test set for Ship.
No UI code lives here.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from .datasets import Dataset, load_dataset
from .flow import EvalConfig, ModelID, MODELS

# ── Constants ─────────────────────────────────────────────────────────────────

_CV_FOLDS     = 5
_RANDOM_STATE = 42

# Neighbour counts swept by the KNN k validation curve (small k = high variance,
# large k = high bias). Mirrors the grid validated in the pedagogy script.
_K_GRID = [1, 3, 5, 7, 9, 15, 21, 31, 51, 75]
_DEFAULT_K = 5


# ── Data types ────────────────────────────────────────────────────────────────

@dataclass
class CVPredictions:
    """Raw CV predictions on the training split — independent of cost parameters."""
    model_id: ModelID
    y_pred:   np.ndarray
    y_proba:  np.ndarray | None     # None for models without predict_proba


@dataclass
class ModelResult:
    model_id:  ModelID
    accuracy:  float
    macro_f1:  float
    real_cost: float
    cm:        np.ndarray


@dataclass
class ShipScore:
    model_id:           ModelID
    test_cost:          float
    test_accuracy:      float
    test_f1:            float
    baseline_test_cost: float
    best_test_cost:     float
    # 0 = matched naive baseline, 1 = matched best possible model
    fraction_of_best:   float


# ── Model construction ────────────────────────────────────────────────────────

def _build_model(model_id: ModelID, n_classes: int, positive_idx: list[int],
                 cost_fn: float, cost_fp: float, seed: int = _RANDOM_STATE,
                 knn_k: int = _DEFAULT_K):
    """Instantiate the sklearn estimator for model_id.

    Cost-weight models up-weight every event ("positive") class by the cost
    ratio; the safe/negative class(es) keep weight 1.0. Distance- and
    gradient-based families (KNN, logistic regression) are wrapped in a
    StandardScaler pipeline, since unlike trees they are not scale-invariant.
    """
    match model_id:
        case ModelID.BASELINE:
            return DummyClassifier(strategy="most_frequent", random_state=seed)
        case ModelID.STUMP:
            return DecisionTreeClassifier(max_depth=1, random_state=seed)
        case ModelID.TREE_D4:
            return DecisionTreeClassifier(max_depth=4, random_state=seed)
        case ModelID.RANDOM_FOREST:
            return RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=seed)
        case ModelID.TREE_BALANCED:
            return DecisionTreeClassifier(max_depth=4, class_weight="balanced", random_state=seed)
        case ModelID.RF_BALANCED:
            return RandomForestClassifier(n_estimators=100, class_weight="balanced",
                                          n_jobs=-1, random_state=seed)
        case ModelID.KNN:
            return make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=knn_k))
        case ModelID.LOGREG:
            return make_pipeline(StandardScaler(),
                                 LogisticRegression(max_iter=1000, random_state=seed))
        case ModelID.LOGREG_BALANCED:
            return make_pipeline(StandardScaler(),
                                 LogisticRegression(max_iter=1000, class_weight="balanced",
                                                    random_state=seed))
        case ModelID.MLP:
            return make_pipeline(
                StandardScaler(),
                MLPClassifier(
                    hidden_layer_sizes=(64, 32),
                    max_iter=500,
                    early_stopping=True,
                    validation_fraction=0.1,
                    n_iter_no_change=15,
                    random_state=seed,
                ),
            )
        case _:
            raise ValueError(f"Unknown ModelID: {model_id}")


# ── Metrics ───────────────────────────────────────────────────────────────────

def _business_cost(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    positive_idx: list[int],
    cost_fn: float,
    cost_fp: float,
) -> float:
    """Mean per-unit business cost using FN/FP weights.

    Binarises around the event ("positive") class set: a false negative misses
    a true event, a false positive flags a safe unit. Consistent across binary
    and multi-class scenarios.
    """
    true_ev = np.isin(y_true, positive_idx)
    pred_ev = np.isin(y_pred, positive_idx)
    fn = int((true_ev & ~pred_ev).sum())
    fp = int((~true_ev & pred_ev).sum())
    return (fn * cost_fn + fp * cost_fp) / len(y_true)


# ── CV training ───────────────────────────────────────────────────────────────

def run_cv(model_id: ModelID, dataset: Dataset, cost_fn: float, cost_fp: float,
           seed: int = _RANDOM_STATE, knn_k: int = _DEFAULT_K,
           n_splits: int = _CV_FOLDS) -> CVPredictions:
    """Run stratified CV on the training split; return raw predictions."""
    cv    = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    model = _build_model(model_id, len(dataset.class_names), dataset.positive_idx,
                         cost_fn, cost_fp, seed=seed, knn_k=knn_k)

    y_pred  = cross_val_predict(model, dataset.X_train, dataset.y_train, cv=cv)
    y_proba = None
    if MODELS[model_id].has_proba:
        y_proba = cross_val_predict(model, dataset.X_train, dataset.y_train,
                                    cv=cv, method="predict_proba")
    return CVPredictions(model_id=model_id, y_pred=y_pred, y_proba=y_proba)


def metrics_from_preds(cv: CVPredictions, dataset: Dataset, eval_config: EvalConfig) -> ModelResult:
    """Compute ModelResult from cached CV predictions and current EvalConfig."""
    return ModelResult(
        model_id=cv.model_id,
        accuracy=accuracy_score(dataset.y_train, cv.y_pred),
        macro_f1=f1_score(dataset.y_train, cv.y_pred, average="macro", zero_division=0),
        real_cost=_business_cost(dataset.y_train, cv.y_pred, dataset.positive_idx,
                                  eval_config.cost_fn, eval_config.cost_fp),
        cm=confusion_matrix(dataset.y_train, cv.y_pred),
    )


def _apply_threshold(y_proba: np.ndarray, dataset: Dataset, threshold: float) -> np.ndarray:
    """Predict labels from binary proba by thresholding the event-class score.

    Only valid for binary scenarios (single positive vs. single negative class).
    """
    pos_idx = dataset.positive_idx[0]
    neg_idx = dataset.negative_idx[0]
    return np.where(y_proba[:, pos_idx] >= threshold, pos_idx, neg_idx)


# ── Engine ────────────────────────────────────────────────────────────────────

class Engine:
    """Stateful ML engine: caches CV predictions, computes metrics on demand."""

    def __init__(self, dataset_id: str = "thyroid", seed: int = _RANDOM_STATE) -> None:
        self._seed = seed
        print(f"Loading dataset ({dataset_id}) …")
        self.dataset = load_dataset(dataset_id, seed=seed)
        self._cv_cache: dict[tuple, CVPredictions] = {}
        self._baseline_test_cost: float | None = None
        self._best_test_cost:     float | None = None

    def train(self, model_id: ModelID, eval_config: EvalConfig,
              knn_k: int = _DEFAULT_K) -> ModelResult:
        """Run (or retrieve cached) CV for model_id and return metrics."""
        key = self._cache_key(model_id, eval_config, knn_k)
        if key not in self._cv_cache:
            # MLP uses 2-fold CV (all samples covered, half the fits vs. 5-fold)
            # combined with early_stopping inside the model — fast enough for a game.
            n_splits = 2 if model_id == ModelID.MLP else _CV_FOLDS
            self._cv_cache[key] = run_cv(
                model_id, self.dataset, eval_config.cost_fn, eval_config.cost_fp,
                seed=self._seed, knn_k=knn_k, n_splits=n_splits,
            )
        return metrics_from_preds(self._cv_cache[key], self.dataset, eval_config)

    def get_result(self, model_id: ModelID, eval_config: EvalConfig,
                   knn_k: int = _DEFAULT_K) -> ModelResult | None:
        """Return metrics for a previously trained model; None if not trained yet."""
        key   = self._cache_key(model_id, eval_config, knn_k)
        preds = self._cv_cache.get(key)
        return metrics_from_preds(preds, self.dataset, eval_config) if preds else None

    def refresh_results(
        self,
        trained: list[ModelID],
        eval_config: EvalConfig,
        knn_k: int = _DEFAULT_K,
    ) -> dict[ModelID, ModelResult]:
        """Recompute metrics for all trained models under a new EvalConfig."""
        return {
            mid: self.get_result(mid, eval_config, knn_k)
            for mid in trained
            if self.get_result(mid, eval_config, knn_k) is not None
        }

    def threshold_sweep(
        self,
        model_id: ModelID,
        eval_config: EvalConfig,
        n_steps: int = 50,
    ) -> tuple[list[tuple[float, float, float, float, list[list[int]]]], float]:
        """Sweep classification thresholds on the CV out-of-fold probabilities.

        Returns (threshold, cost, f1, accuracy, confusion_matrix) rows and the
        cost-optimal threshold. The per-row confusion matrix lets the UI redraw
        the matrix as the threshold slider moves without another round trip.
        """
        key = self._cache_key(model_id, eval_config)
        cv  = self._cv_cache.get(key)
        if cv is None or cv.y_proba is None or cv.y_proba.shape[1] != 2:
            return [], 0.5

        y_true = self.dataset.y_train
        rows: list[tuple[float, float, float, float, list[list[int]]]] = []
        for t in np.linspace(0.05, 0.95, n_steps):
            y_pred = _apply_threshold(cv.y_proba, self.dataset, float(t))
            cost   = _business_cost(y_true, y_pred, self.dataset.positive_idx,
                                    eval_config.cost_fn, eval_config.cost_fp)
            f1     = f1_score(y_true, y_pred, average="macro", zero_division=0)
            acc    = accuracy_score(y_true, y_pred)
            cm     = confusion_matrix(y_true, y_pred).tolist()
            rows.append((float(t), cost, f1, acc, cm))

        best_t = min(rows, key=lambda r: r[1])[0] if rows else 0.5
        return rows, best_t

    def k_sweep(
        self,
        eval_config: EvalConfig,
        k_grid: list[int] = _K_GRID,
    ) -> tuple[list[tuple[int, float, float, float, list[list[int]]]], int]:
        """Validation curve over KNN's neighbour count k.

        For each k, run (and cache) a scaled-KNN CV and compute
        (k, cost, f1, accuracy, confusion_matrix). Returns the rows and the
        cost-optimal k. Unlike the threshold sweep — which reuses one model's
        cached probabilities — each k is a distinct model, so each is trained
        once and cached by (KNN, k) for instant reselection.
        """
        y_true = self.dataset.y_train
        rows: list[tuple[int, float, float, float, list[list[int]]]] = []
        for k in k_grid:
            key = self._cache_key(ModelID.KNN, eval_config, k)
            if key not in self._cv_cache:
                self._cv_cache[key] = run_cv(
                    ModelID.KNN, self.dataset, eval_config.cost_fn, eval_config.cost_fp,
                    seed=self._seed, knn_k=k,
                )
            y_pred = self._cv_cache[key].y_pred
            cost   = _business_cost(y_true, y_pred, self.dataset.positive_idx,
                                    eval_config.cost_fn, eval_config.cost_fp)
            f1     = f1_score(y_true, y_pred, average="macro", zero_division=0)
            acc    = accuracy_score(y_true, y_pred)
            cm     = confusion_matrix(y_true, y_pred).tolist()
            rows.append((int(k), cost, f1, acc, cm))

        best_k = min(rows, key=lambda r: r[1])[0] if rows else _DEFAULT_K
        return rows, best_k

    def result_at_threshold(
        self,
        model_id: ModelID,
        eval_config: EvalConfig,
        threshold: float,
        knn_k: int = _DEFAULT_K,
    ) -> ModelResult | None:
        """Compute ModelResult applying a custom threshold to cached CV probas."""
        key = self._cache_key(model_id, eval_config, knn_k)
        cv  = self._cv_cache.get(key)
        if cv is None:
            return None
        if cv.y_proba is not None and cv.y_proba.shape[1] == 2:
            y_pred = _apply_threshold(cv.y_proba, self.dataset, threshold)
        else:
            y_pred = cv.y_pred
        y_true = self.dataset.y_train
        return ModelResult(
            model_id=model_id,
            accuracy=accuracy_score(y_true, y_pred),
            macro_f1=f1_score(y_true, y_pred, average="macro", zero_division=0),
            real_cost=_business_cost(y_true, y_pred, self.dataset.positive_idx,
                                     eval_config.cost_fn, eval_config.cost_fp),
            cm=confusion_matrix(y_true, y_pred),
        )

    def test_cost(self, model_id: ModelID, eval_config: EvalConfig, threshold: float = 0.5,
                  knn_k: int = _DEFAULT_K) -> float:
        """Business cost of model_id on the held-out test set (refit on full train).

        The web game's Ship uses this directly — the test set is consulted once,
        with no baseline/optimal reference (scoring there is by traps hit).
        """
        return self._test_cost(model_id, eval_config, threshold=threshold, knn_k=knn_k)

    def ship(self, model_id: ModelID, eval_config: EvalConfig, threshold: float = 0.5,
             knn_k: int = _DEFAULT_K) -> ShipScore:
        """Evaluate on held-out test set and return a score vs. optimal."""
        user_cost, user_acc, user_f1 = self._test_metrics(
            model_id, eval_config, threshold=threshold, knn_k=knn_k,
        )
        baseline_cost = self._get_baseline_test_cost(eval_config)
        best_cost     = self._get_best_test_cost(eval_config)

        span     = baseline_cost - best_cost
        fraction = (baseline_cost - user_cost) / span if span > 1e-9 else 1.0

        return ShipScore(
            model_id=model_id,
            test_cost=user_cost,
            test_accuracy=user_acc,
            test_f1=user_f1,
            baseline_test_cost=baseline_cost,
            best_test_cost=best_cost,
            fraction_of_best=max(0.0, min(1.0, fraction)),
        )

    # ── Private helpers ───────────────────────────────────────────────────────

    def _cache_key(self, model_id: ModelID, eval_config: EvalConfig,
                   knn_k: int = _DEFAULT_K) -> tuple:
        """Key CV predictions by the parameters that actually affect training.

        Cost params only matter for cost-weight models; k only for KNN.
        """
        if model_id == ModelID.KNN:
            return (model_id, knn_k)
        return (model_id,)

    def _test_metrics(self, model_id: ModelID, eval_config: EvalConfig, threshold: float = 0.5,
                      knn_k: int = _DEFAULT_K) -> tuple[float, float, float]:
        """Train on full training split; return (cost, accuracy, macro_f1) on test split."""
        model = _build_model(model_id, len(self.dataset.class_names), self.dataset.positive_idx,
                             eval_config.cost_fn, eval_config.cost_fp, seed=self._seed, knn_k=knn_k)
        model.fit(self.dataset.X_train, self.dataset.y_train)
        if threshold != 0.5 and MODELS[model_id].has_proba:
            y_pred = _apply_threshold(
                model.predict_proba(self.dataset.X_test), self.dataset, threshold,
            )
        else:
            y_pred = model.predict(self.dataset.X_test)
        cost = _business_cost(
            self.dataset.y_test, y_pred, self.dataset.positive_idx,
            eval_config.cost_fn, eval_config.cost_fp,
        )
        acc = accuracy_score(self.dataset.y_test, y_pred)
        f1  = f1_score(self.dataset.y_test, y_pred, average="macro", zero_division=0)
        return cost, acc, f1

    def _test_cost(self, model_id: ModelID, eval_config: EvalConfig, threshold: float = 0.5,
                   knn_k: int = _DEFAULT_K) -> float:
        return self._test_metrics(model_id, eval_config, threshold=threshold, knn_k=knn_k)[0]

    def _get_baseline_test_cost(self, eval_config: EvalConfig) -> float:
        if self._baseline_test_cost is None:
            self._baseline_test_cost = self._test_cost(ModelID.BASELINE, eval_config)
        return self._baseline_test_cost

    def _get_best_test_cost(self, eval_config: EvalConfig) -> float:
        # RF balanced is the empirically best model on this dataset
        if self._best_test_cost is None:
            self._best_test_cost = self._test_cost(ModelID.RF_BALANCED, eval_config)
        return self._best_test_cost
