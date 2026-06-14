import math
from typing import Any

import numpy as np
import seaborn as sns
from pydantic import BaseModel
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report as _skl_report
from sklearn.metrics import confusion_matrix as _skl_cm
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.tree import _tree as _sklearn_tree

# ── Data (loaded once at module level) ───────────────────────────────────────

_FEATURES    = ['bill_length_mm', 'bill_depth_mm', 'flipper_length_mm', 'body_mass_g']
_CLASS_NAMES = ['Adelie', 'Chinstrap', 'Gentoo']
_COLORS      = ['#1f77b4', '#ff7f0e', '#2ca02c']   # standard matplotlib tab10
_ISLANDS     = ['Biscoe', 'Dream', 'Torgersen']    # sorted alphabetically
_FEAT_SHORT  = {
    'bill_length_mm':    'bill length',
    'bill_depth_mm':     'bill depth',
    'flipper_length_mm': 'flipper len.',
    'body_mass_g':       'body mass',
}


def _load() -> tuple:
    df = sns.load_dataset('penguins').dropna()
    le = LabelEncoder().fit(_CLASS_NAMES)
    X  = df[_FEATURES].values
    y  = le.transform(df['species'])
    islands = LabelEncoder().fit(_ISLANDS).transform(df['island'])
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    return X_tr, X_te, y_tr, y_te, X, y, islands


_X_train, _X_test, _y_train, _y_test, _X_all, _y_all, _islands_all = _load()


# ── Tree diagram: custom stacked-bar renderer ─────────────────────────────────

def _tree_src(clf: DecisionTreeClassifier) -> str:
    """Return an inline SVG of the tree. Each node has a data-tooltip attribute."""
    t = clf.tree_

    H_SPACE  = 80
    V_SPACE  = 88
    BAR_W    = 54
    BAR_H    = 17
    PAD_T    = 22   # room for one-line label above root bar
    PAD_B    = 10
    TEXT_PAD = 3    # gap between label baseline and bar top

    x_pos      = [0.0] * t.node_count
    node_depth = [0]   * t.node_count
    _lc        = [0]

    def _layout(node: int, d: int) -> None:
        node_depth[node] = d
        if t.children_left[node] == _sklearn_tree.TREE_LEAF:
            x_pos[node] = (_lc[0] + 0.5) * H_SPACE
            _lc[0] += 1
        else:
            _layout(t.children_left[node], d + 1)
            _layout(t.children_right[node], d + 1)
            x_pos[node] = (x_pos[t.children_left[node]] + x_pos[t.children_right[node]]) / 2

    _layout(0, 0)
    n_leaves = _lc[0]
    max_d    = max(node_depth)

    W = n_leaves * H_SPACE
    H = PAD_T + max_d * V_SPACE + BAR_H / 2 + PAD_B

    def _cx(n: int) -> float: return x_pos[n]
    def _cy(n: int) -> float: return PAD_T + node_depth[n] * V_SPACE

    out: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg"'
        f' viewBox="0 0 {W:.0f} {H:.1f}"'
        f' preserveAspectRatio="xMidYMin meet"'
        f' width="100%" height="100%">',
        f'<rect width="{W:.0f}" height="{H:.1f}" fill="#fff"/>',
    ]

    # ── edges (drawn first, behind nodes) ────────────────────────────────────
    for node in range(t.node_count):
        if t.children_left[node] == _sklearn_tree.TREE_LEAF:
            continue
        for child in (t.children_left[node], t.children_right[node]):
            out.append(
                f'<line x1="{_cx(node):.1f}" y1="{_cy(node) + BAR_H/2:.1f}"'
                f' x2="{_cx(child):.1f}" y2="{_cy(child) - BAR_H/2:.1f}"'
                f' stroke="#ccc" stroke-width="1.2"/>'
            )

    # ── nodes ─────────────────────────────────────────────────────────────────
    for node in range(t.node_count):
        cx, cy  = _cx(node), _cy(node)
        vals    = t.value[node][0]
        total   = float(vals.sum())
        n_s     = int(t.n_node_samples[node])
        is_leaf = t.children_left[node] == _sklearn_tree.TREE_LEAF
        gini    = float(t.impurity[node])
        maj_i   = int(vals.argmax())
        maj_pct = 100.0 * vals[maj_i] / total if total > 0 else 0.0

        # tooltip (data-tooltip attr; JS renders floating div on mousemove) ─────
        actual_counts = [
            round(float(vals[i]) / total * n_s) if total > 0 else 0
            for i in range(len(_CLASS_NAMES))
        ]
        cls_str = '  '.join(f'{_CLASS_NAMES[i]}: {actual_counts[i]}' for i in range(len(_CLASS_NAMES)))
        probs   = [float(vals[i]) / total for i in range(len(_CLASS_NAMES))] if total > 0 else []
        entropy = -sum(p * math.log2(p) for p in probs if p > 0)
        impurity_line = f'Gini: {gini:.3f}  Entropy: {entropy:.3f}'
        if is_leaf:
            tt = (f'Predicted: {_CLASS_NAMES[maj_i]} ({maj_pct:.0f}%)\n'
                  f'Samples: {n_s}\n{cls_str}\n{impurity_line}')
        else:
            feat = _FEAT_SHORT[_FEATURES[t.feature[node]]]
            thr  = t.threshold[node]
            tt   = (f'Split: {feat} ≤ {thr:.2f}\n'
                    f'Samples: {n_s}\n{cls_str}\n{impurity_line}')
        tt_esc = (tt.replace('&', '&amp;').replace('<', '&lt;')
                    .replace('>', '&gt;').replace('"', '&quot;')
                    .replace('\n', '&#10;'))

        show_text = not is_leaf
        out.append(f'<g style="cursor:default" data-tooltip="{tt_esc}">')

        # stacked bar ─────────────────────────────────────────────────────────
        x0 = cx - BAR_W / 2
        for i, count in enumerate(vals):
            if total > 0 and count > 0:
                w = float(count) / total * BAR_W
                out.append(
                    f'<rect x="{x0:.2f}" y="{cy - BAR_H/2:.2f}"'
                    f' width="{w:.2f}" height="{BAR_H:.0f}" fill="{_COLORS[i]}"/>'
                )
                x0 += w

        # bar outline ─────────────────────────────────────────────────────────
        out.append(
            f'<rect x="{cx - BAR_W/2:.2f}" y="{cy - BAR_H/2:.2f}"'
            f' width="{BAR_W:.0f}" height="{BAR_H:.0f}"'
            f' fill="none" stroke="#888" stroke-width="0.8"/>'
        )

        # split label: one line above bar (non-compact internal only)
        if show_text:
            feat  = _FEAT_SHORT[_FEATURES[t.feature[node]]]
            thr   = t.threshold[node]
            y_lbl = cy - BAR_H / 2 - TEXT_PAD
            out.append(
                f'<text x="{cx:.1f}" y="{y_lbl:.1f}"'
                f' text-anchor="middle" font-size="7.5" font-weight="600"'
                f' fill="#222" font-family="system-ui,sans-serif">'
                f'{feat} ≤ {thr:.1f}</text>'
            )

        out.append('</g>')

    out.append('</svg>')
    return ''.join(out)


# ── Forest grid: per-tree stats for 10×10 dot plot ───────────────────────────

def _per_tree_stats(rf: RandomForestClassifier) -> list[dict]:
    """Return per-tree stats + 10×10 grid positions sorted best OOB first."""
    N = len(rf.estimators_)
    n_leaves_arr  = np.array([e.tree_.n_leaves for e in rf.estimators_], dtype=int)
    max_depth_arr = np.array([e.tree_.max_depth for e in rf.estimators_], dtype=int)
    n_feat_arr    = np.array(
        [len({int(f) for f in e.tree_.feature if f >= 0}) for e in rf.estimators_],
        dtype=int,
    )

    n_tr = len(_X_train)
    oob_acc_arr = np.empty(N)
    for i, (est, boot_idx) in enumerate(zip(rf.estimators_, rf.estimators_samples_)):
        oob_mask = np.ones(n_tr, dtype=bool)
        oob_mask[np.unique(boot_idx)] = False
        oob_acc_arr[i] = (
            float(est.score(_X_train[oob_mask], _y_train[oob_mask]))
            if oob_mask.sum() > 0 else float('nan')
        )

    order     = np.argsort(oob_acc_arr)[::-1]   # best OOB → index 0
    grid_cols = (np.arange(N) % 10).astype(float)
    grid_rows = (np.arange(N) // 10).astype(float)
    rng       = np.random.default_rng(7)
    x_pos     = grid_cols[order] + rng.uniform(-0.22, 0.22, N)
    y_pos     = grid_rows[order] + rng.uniform(-0.18, 0.18, N)

    leaf_min = float(n_leaves_arr.min())
    leaf_rng = max(float(n_leaves_arr.max()) - leaf_min, 1.0)

    result = []
    for rank in range(N):
        i      = int(order[rank])
        leaves = int(n_leaves_arr[i])
        result.append({
            'x':          round(float(x_pos[rank]), 4),
            'y':          round(float(y_pos[rank]), 4),
            'n_leaves':   leaves,
            'max_depth':  int(max_depth_arr[i]),
            'oob_acc':    round(float(oob_acc_arr[i]), 4),
            'n_features': int(n_feat_arr[i]),
            'size':       round(5.0 + (leaves - leaf_min) / leaf_rng * 13.0, 2),
        })
    return result


# ── Pydantic models ───────────────────────────────────────────────────────────

class TrainRequest(BaseModel):
    max_depth: int = 3


class DepthResult(BaseModel):
    depth:     int
    tree_src:  str
    train_acc: float
    test_acc:  float


class TrainResponse(BaseModel):
    depths:                 list[DepthResult]
    feature_importances:    dict[str, float]
    report:                 dict
    train_confusion_matrix: list[list[int]]
    test_confusion_matrix:  list[list[int]]


class ScatterResponse(BaseModel):
    scatter:      dict[str, list]   # feature name → float list; 'species'/'island' → int list
    class_names:  list[str]
    class_colors: list[str]
    island_names: list[str]


class RFResponse(BaseModel):
    train_acc:           float
    test_acc:            float
    feature_importances: dict[str, float]
    report:              dict
    forest_grid:         list[dict]


# ── Endpoints ─────────────────────────────────────────────────────────────────

def train(req: TrainRequest) -> TrainResponse:
    depths:   list[DepthResult]          = []
    last_clf: DecisionTreeClassifier | None = None

    for d in range(1, req.max_depth + 1):
        clf = DecisionTreeClassifier(max_depth=d, random_state=42)
        clf.fit(_X_train, _y_train)
        last_clf = clf

        depths.append(DepthResult(
            depth=d,
            tree_src=_tree_src(clf),
            train_acc=round(float(clf.score(_X_train, _y_train)), 4),
            test_acc=round(float(clf.score(_X_test, _y_test)), 4),
        ))

    importances = {
        f: round(float(v), 4)
        for f, v in zip(_FEATURES, last_clf.feature_importances_)
    }

    raw = _skl_report(_y_test, last_clf.predict(_X_test),
                      target_names=_CLASS_NAMES, output_dict=True, zero_division=0)
    report = {
        'classes': [
            {
                'name':      name,
                'precision': round(raw[name]['precision'], 3),
                'recall':    round(raw[name]['recall'], 3),
                'f1':        round(raw[name]['f1-score'], 3),
                'support':   int(raw[name]['support']),
            }
            for name in _CLASS_NAMES
        ],
        'accuracy': round(float(raw['accuracy']), 4),
    }

    labels       = list(range(len(_CLASS_NAMES)))
    y_pred_test  = last_clf.predict(_X_test)
    y_pred_train = last_clf.predict(_X_train)
    test_cm  = _skl_cm(_y_test,  y_pred_test,  labels=labels)
    train_cm = _skl_cm(_y_train, y_pred_train, labels=labels)
    return TrainResponse(depths=depths, feature_importances=importances, report=report,
                         train_confusion_matrix=train_cm.tolist(),
                         test_confusion_matrix=test_cm.tolist())


def scatter() -> ScatterResponse:
    data: dict[str, list] = {
        f: [float(v) for v in _X_all[:, i]]
        for i, f in enumerate(_FEATURES)
    }
    data['species'] = [int(v) for v in _y_all]
    data['island']  = [int(v) for v in _islands_all]
    return ScatterResponse(scatter=data, class_names=_CLASS_NAMES,
                           class_colors=_COLORS, island_names=_ISLANDS)


def train_rf() -> RFResponse:
    rf = RandomForestClassifier(n_estimators=100, oob_score=True, random_state=42)
    rf.fit(_X_train, _y_train)
    importances = {
        f: round(float(v), 4)
        for f, v in zip(_FEATURES, rf.feature_importances_)
    }
    raw = _skl_report(_y_test, rf.predict(_X_test),
                      target_names=_CLASS_NAMES, output_dict=True, zero_division=0)
    report = {
        'classes': [
            {
                'name':      name,
                'precision': round(raw[name]['precision'], 3),
                'recall':    round(raw[name]['recall'], 3),
                'f1':        round(raw[name]['f1-score'], 3),
                'support':   int(raw[name]['support']),
            }
            for name in _CLASS_NAMES
        ],
        'accuracy': round(float(raw['accuracy']), 4),
    }
    return RFResponse(
        train_acc=round(float(rf.score(_X_train, _y_train)), 4),
        test_acc=round(float(rf.score(_X_test, _y_test)), 4),
        feature_importances=importances,
        report=report,
        forest_grid=_per_tree_stats(rf),
    )
