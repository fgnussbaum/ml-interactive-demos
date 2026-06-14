"""
Dataset registry for the Model Progression game — the "unifying gate".

Maps each configured raw dataset to a canonical ``Dataset`` so everything
downstream (the model ladder in engine.py, the game graph in config.yaml, and
the frontend) stays dataset-agnostic and models become swappable.

Declarative metadata (labels, scenarios, cost polarity, source files) lives in
``datasets.yaml``. The raw->labels logic that YAML cannot express (numeric
binning, ARFF decode, categorical remaps) lives in a ``DatasetPreprocessor``
subclass registered by name, mirroring how guards are named from config.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.io.arff import loadarff
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

_REPO_ROOT    = Path(__file__).parent.parent.parent
_DATA_DIR     = _REPO_ROOT / "data"
_CONFIG       = Path(__file__).parent / "datasets.yaml"
_TEST_SIZE    = 0.2
_RANDOM_STATE = 42

_DATA_DIR.mkdir(exist_ok=True)


# ── Canonical dataset (the gate everything downstream consumes) ────────────────

@dataclass
class Dataset:
    """Dataset-agnostic training payload produced from any raw source.

    ``positive_idx`` are the encoded indices of the "event" class(es) the
    business pays to recover (a false negative misses one); ``negative_idx`` is
    the complement — the safe default the majority-class baseline predicts.
    """
    X_train:       np.ndarray
    X_test:        np.ndarray
    y_train:       np.ndarray
    y_test:        np.ndarray
    class_names:   list[str]
    feature_names: list[str]
    positive_idx:  list[int]
    negative_idx:  list[int]
    dataset_id:    str
    scenario:      str
    unit_noun:     str


# ── Spec dataclasses (loaded from datasets.yaml) ───────────────────────────────

@dataclass(frozen=True)
class ScenarioSpec:
    id:               str
    label:            str
    labels:           dict[str, str] | None   # raw-value -> class label (categorical remap)
    positive_classes: list[str] | None
    negative_classes: list[str] | None


@dataclass(frozen=True)
class DatasetSpec:
    id:              str
    title:           str
    unit_noun:       str
    blurb:           str
    intro:           str
    eda_callout:        str
    eda_callout_title:  str
    eda_note:           str
    game_callout:       str
    game_callout_title: str
    game_note:          str
    citation:        str
    cost_labels:     dict[str, str]
    cost_defaults:   dict[str, float]
    show_cost:       bool
    exclude_models:  list[str]
    source:          dict
    preprocessor:    str
    # Single class binning (formerly under scenarios:).
    labels:           dict[str, str] | None   # raw-value -> class name remap
    positive_classes: list[str] | None
    negative_classes: list[str] | None
    # Per-dataset node descriptions; frontend falls back to config.yaml defaults.
    node_descriptions: dict[str, str]
    # Quip buckets keyed by routing bucket name; consumed by game.quips.pick_quip.
    quips: dict


@dataclass(frozen=True)
class ClassStat:
    """One class's share of a scenario, with its cost role (event vs. safe)."""
    name:  str
    count: int
    prop:  float
    role:  str   # "event" | "safe"


# ── Preprocessor ABC + registry ────────────────────────────────────────────────

_PREPROCESSORS: dict[str, type["DatasetPreprocessor"]] = {}


def _register(name: str):
    """Register a DatasetPreprocessor subclass under its YAML `preprocessor` name."""
    def deco(cls: type["DatasetPreprocessor"]) -> type["DatasetPreprocessor"]:
        _PREPROCESSORS[name] = cls
        return cls
    return deco


def _encode_numeric(df: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    """Encode every column to a numeric float matrix (shared feature path).

    Categorical/object columns are label-encoded; remaining values are coerced
    to numeric with median imputation for any non-parseable entries.

    Args:
        df: Feature-only DataFrame (target already removed).

    Returns:
        Tuple of (float feature matrix, ordered feature-name list).
    """
    out = df.copy()
    for col in out.columns:
        if out[col].dtype == "object" or str(out[col].dtype) == "category":
            out[col] = LabelEncoder().fit_transform(out[col].astype(str))
        out[col] = pd.to_numeric(out[col], errors="coerce")
        out[col] = out[col].fillna(out[col].median())
    return out.to_numpy(dtype=float), list(out.columns)


class DatasetPreprocessor(ABC):
    """Maps one raw dataset to (features, string labels) for a scenario."""

    def __init__(self, spec: DatasetSpec) -> None:
        self.spec = spec

    @abstractmethod
    def load_raw(self) -> pd.DataFrame:
        """Return the raw DataFrame, caching or downloading as needed."""

    @abstractmethod
    def make_labels(self, df: pd.DataFrame, scenario: ScenarioSpec) -> pd.Series:
        """Map raw rows to string class labels (NaN for rows to drop)."""

    @abstractmethod
    def make_features(self, df: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
        """Return the numeric feature matrix and feature-name list (target removed)."""


@_register("thyroid")
class ThyroidPreprocessor(DatasetPreprocessor):
    """Thyroid-ann: categorical target remap + generic feature encoding."""

    def load_raw(self) -> pd.DataFrame:
        src       = self.spec.source
        cache     = _DATA_DIR / src["file"]
        if cache.exists():
            return pd.read_csv(cache)
        arff = _DATA_DIR / src["arff"]
        if arff.exists():
            data, _ = loadarff(arff)
            df = pd.DataFrame(data)
            for col in df.select_dtypes([object]):
                df[col] = df[col].str.decode("utf-8")
            df.to_csv(cache, index=False)
            return df
        print(f"Downloading {src['openml']} from OpenML (first run only) …")
        df = fetch_openml(name=src["openml"], as_frame=True, parser="auto").frame
        df.to_csv(cache, index=False)
        return df

    def make_labels(self, df: pd.DataFrame, scenario: ScenarioSpec) -> pd.Series:
        target = df.columns[-1]
        raw    = df[target].astype(str).str.strip()
        return raw.map(scenario.labels)

    def make_features(self, df: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
        feat_df = df.drop(columns=[df.columns[-1]])
        feat_df = feat_df.drop(columns=["V17"], errors="ignore")
        return _encode_numeric(feat_df)


@_register("seeds")
class SeedsPreprocessor(DatasetPreprocessor):
    """UCI Seeds: three wheat varieties from geometric kernel measurements."""

    _CLASS_MAP: dict[int, str] = {0: "Kama", 1: "Rosa", 2: "Canadian"}

    def load_raw(self) -> pd.DataFrame:
        cache = _DATA_DIR / self.spec.source["file"]
        if not cache.exists():
            raise FileNotFoundError(
                f"Missing {cache}. Expected data/{self.spec.source['file']}."
            )
        return pd.read_csv(cache)

    def make_labels(self, df: pd.DataFrame, scenario: ScenarioSpec) -> pd.Series:
        return df["target"].map(self._CLASS_MAP)

    def make_features(self, df: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
        return _encode_numeric(df.drop(columns=["target"]))


@_register("wine")
class WinePreprocessor(DatasetPreprocessor):
    """WineQT: numeric quality binning + drop of bookkeeping columns."""

    _DROP_COLS = ("quality", "Id")

    def load_raw(self) -> pd.DataFrame:
        cache = _DATA_DIR / self.spec.source["file"]
        if not cache.exists():
            raise FileNotFoundError(
                f"Missing {cache}. Download the Kaggle 'WineQT' dataset and save "
                f"it as data/{self.spec.source['file']}."
            )
        return pd.read_csv(cache)

    def make_labels(self, df: pd.DataFrame, scenario: ScenarioSpec) -> pd.Series:
        labels = np.where(df["quality"] >= 7, "good", "not_good")
        return pd.Series(labels, index=df.index)

    def make_features(self, df: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
        drop = [c for c in self._DROP_COLS if c in df.columns]
        return _encode_numeric(df.drop(columns=drop))


# ── Config loading ──────────────────────────────────────────────────────────

def _load_registry() -> dict[str, DatasetSpec]:
    with open(_CONFIG, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    registry: dict[str, DatasetSpec] = {}
    for ds_id, ds in cfg.items():
        registry[ds_id] = DatasetSpec(
            id=ds_id,
            title=ds["title"],
            unit_noun=ds["unit_noun"],
            blurb=ds.get("blurb", ""),
            intro=ds.get("intro", ""),
            eda_callout=ds.get("eda_callout", ""),
            eda_callout_title=ds.get("eda_callout_title", ""),
            eda_note=ds.get("eda_note", ""),
            game_callout=ds.get("game_callout", ""),
            game_callout_title=ds.get("game_callout_title", ""),
            game_note=ds.get("game_note", ""),
            citation=ds.get("citation", ""),
            cost_labels=ds.get("cost_labels", {}),
            cost_defaults=ds.get("cost_defaults", {}),
            show_cost=ds.get("show_cost", True),
            exclude_models=ds.get("exclude_models", []),
            source=ds["source"],
            preprocessor=ds["preprocessor"],
            labels=ds.get("labels"),
            positive_classes=ds.get("positive_classes"),
            negative_classes=ds.get("negative_classes"),
            node_descriptions=ds.get("node_descriptions", {}),
            quips=ds.get("quips", {}),
        )
    return registry


REGISTRY: dict[str, DatasetSpec] = _load_registry()


# ── Build canonical dataset ────────────────────────────────────────────────────

def _resolve_polarity(class_names: list[str], scenario: ScenarioSpec) -> tuple[list[int], list[int]]:
    """Split encoded class indices into (positive/event, negative/safe) sets.

    Exactly one of ``positive_classes`` / ``negative_classes`` must be set; the
    other side is the complement.
    """
    if (scenario.positive_classes is None) == (scenario.negative_classes is None):
        raise ValueError(
            f"Scenario {scenario.id!r}: set exactly one of positive_classes / negative_classes."
        )
    if scenario.positive_classes is not None:
        named, side = set(scenario.positive_classes), "positive"
    else:
        named, side = set(scenario.negative_classes), "negative"

    unknown = named - set(class_names)
    if unknown:
        raise ValueError(f"Scenario {scenario.id!r}: {side}_classes {sorted(unknown)} not in {class_names}")

    in_named  = [i for i, n in enumerate(class_names) if n in named]
    out_named = [i for i, n in enumerate(class_names) if n not in named]
    return (in_named, out_named) if side == "positive" else (out_named, in_named)


def _resolve_spec(dataset_id: str) -> tuple[DatasetSpec, ScenarioSpec]:
    """Look up a dataset and build its single internal ScenarioSpec."""
    if dataset_id not in REGISTRY:
        raise ValueError(f"Unknown dataset: {dataset_id!r}")
    spec = REGISTRY[dataset_id]
    scen = ScenarioSpec(
        id="default",
        label="",
        labels=spec.labels,
        positive_classes=spec.positive_classes,
        negative_classes=spec.negative_classes,
    )
    return spec, scen


def _prepare(spec: DatasetSpec, scen: ScenarioSpec):
    """Run a dataset through its preprocessor to encoded features + labels.

    Returns:
        Tuple of (X, y, class_names, feature_names, positive_idx, negative_idx).
    """
    pp     = _PREPROCESSORS[spec.preprocessor](spec)
    df     = pp.load_raw()
    labels = pp.make_labels(df, scen)

    mask = labels.notna()
    if not mask.all():
        df, labels = df.loc[mask], labels.loc[mask]

    X, feature_names = pp.make_features(df)

    le          = LabelEncoder()
    y           = le.fit_transform(labels)
    class_names = list(le.classes_)
    positive_idx, negative_idx = _resolve_polarity(class_names, scen)
    return X, y, class_names, feature_names, positive_idx, negative_idx


def load_dataset(dataset_id: str = "thyroid", seed: int = _RANDOM_STATE) -> Dataset:
    """Load, label, encode, and split any registered dataset into canonical form.

    Args:
        dataset_id: Key in datasets.yaml (e.g. "thyroid", "wine").
        seed: Random seed for the stratified train/test split.

    Returns:
        Canonical ``Dataset`` consumed by the engine.

    Raises:
        ValueError: Unknown dataset_id.
    """
    spec, scen = _resolve_spec(dataset_id)
    X, y, class_names, feature_names, positive_idx, negative_idx = _prepare(spec, scen)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=_TEST_SIZE, stratify=y, random_state=seed,
    )
    return Dataset(
        X_train=X_train, X_test=X_test,
        y_train=y_train, y_test=y_test,
        class_names=class_names,
        feature_names=feature_names,
        positive_idx=positive_idx,
        negative_idx=negative_idx,
        dataset_id=dataset_id,
        scenario="binary" if len(class_names) == 2 else "multiclass",
        unit_noun=spec.unit_noun,
    )


def scenario_overview(dataset_id: str) -> tuple[int, int, list[ClassStat]]:
    """Compute picker-preview stats without a train/test split.

    Args:
        dataset_id: Key in datasets.yaml.

    Returns:
        Tuple of (n_samples, n_features, ordered class stats).
    """
    spec, scen = _resolve_spec(dataset_id)
    X, y, class_names, _, positive_idx, _ = _prepare(spec, scen)

    counts = np.bincount(y, minlength=len(class_names))
    n      = int(len(y))
    stats  = [
        ClassStat(
            name=class_names[i],
            count=int(counts[i]),
            prop=float(counts[i] / n),
            role="event" if i in positive_idx else "safe",
        )
        for i in range(len(class_names))
    ]
    return n, int(X.shape[1]), stats
