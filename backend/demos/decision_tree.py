import base64
import io
from typing import Any

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle
import seaborn as sns
from fastapi import APIRouter
from pydantic import BaseModel
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report as _skl_report
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.tree import _tree as _sklearn_tree

from dtreeviz import decision_boundaries

router = APIRouter()

# ── Data (loaded once at module level) ───────────────────────────────────────

_FEATURES    = ['bill_length_mm', 'bill_depth_mm', 'flipper_length_mm', 'body_mass_g']
_CLASS_NAMES = ['Adelie', 'Chinstrap', 'Gentoo']
_COLORS      = ['#1f77b4', '#ff7f0e', '#2ca02c']   # standard matplotlib tab10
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
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    return X_tr, X_te, y_tr, y_te, X, y


_X_train, _X_test, _y_train, _y_test, _X_all, _y_all = _load()


# ── Tree diagram: custom stacked-bar renderer ─────────────────────────────────

def _tree_src(clf: DecisionTreeClassifier, *, compact: bool = False) -> str:
    """Render tree with one stacked class-distribution bar per node.

    compact=True suppresses per-node text and tightens spacing; used for depth >= 4
    where the tree is too wide for labels to be readable anyway.
    """
    t        = clf.tree_
    V_SPACE  = 0.85 if compact else 1.1
    LEAF_W   = 0.70 if compact else 0.95
    BAR_W    = 0.75
    BAR_H    = 0.28

    x_pos      = [0.0] * t.node_count
    node_depth = [0]   * t.node_count
    leaf_counter = 0

    def _layout(node: int, d: int) -> None:
        nonlocal leaf_counter
        node_depth[node] = d
        if t.children_left[node] == _sklearn_tree.TREE_LEAF:
            x_pos[node] = float(leaf_counter)
            leaf_counter += 1
        else:
            _layout(t.children_left[node], d + 1)
            _layout(t.children_right[node], d + 1)
            x_pos[node] = (
                x_pos[t.children_left[node]] + x_pos[t.children_right[node]]
            ) / 2

    _layout(0, 0)
    n_leaves = leaf_counter
    max_d    = max(node_depth)

    fig, ax = plt.subplots(
        figsize=(max(4.5, n_leaves * LEAF_W), max(2.0 if compact else 2.5, (max_d + 1) * V_SPACE))
    )
    ax.set_xlim(-0.7, n_leaves - 0.3)
    ax.set_ylim(-max_d * V_SPACE - 0.72, 0.68)
    ax.axis('off')

    for node in range(t.node_count):
        cx    = x_pos[node]
        cy    = -node_depth[node] * V_SPACE
        vals  = t.value[node][0]
        total = float(vals.sum())   # proportions for bar widths
        n     = int(t.n_node_samples[node])

        # Stacked horizontal bar
        x0 = cx - BAR_W / 2
        for count, color in zip(vals, _COLORS):
            w = (count / total) * BAR_W if total > 0 else 0
            if w > 0:
                ax.add_patch(Rectangle(
                    (x0, cy - BAR_H / 2), w, BAR_H,
                    facecolor=color, edgecolor='white', linewidth=0.3,
                ))
                x0 += w

        ax.add_patch(Rectangle(                         # outline
            (cx - BAR_W / 2, cy - BAR_H / 2), BAR_W, BAR_H,
            facecolor='none', edgecolor='#777', linewidth=0.7,
        ))
        if not compact:
            ax.text(cx, cy - BAR_H / 2 - 0.04, f'n={n}',
                    ha='center', va='top', fontsize=7.0, color='#444')

        if t.children_left[node] != _sklearn_tree.TREE_LEAF:
            feat = _FEATURES[t.feature[node]]
            ax.text(cx, cy + BAR_H / 2 + 0.05,
                    f'{_FEAT_SHORT[feat]}\n≤ {t.threshold[node]:.1f}',
                    ha='center', va='bottom', fontsize=6.5,
                    fontweight='bold', color='#222', linespacing=1.2)

            for child in (t.children_left[node], t.children_right[node]):
                ax.plot(
                    [cx, x_pos[child]],
                    [cy - BAR_H / 2, -node_depth[child] * V_SPACE + BAR_H / 2],
                    color='#aaa', linewidth=0.9, zorder=0,
                )

    patches = [Patch(facecolor=c, edgecolor='#666', label=n)
               for c, n in zip(_COLORS, _CLASS_NAMES)]
    ax.legend(handles=patches, loc='upper right', fontsize=7,
              framealpha=0.92, edgecolor='#ccc', handlelength=1.2)

    plt.tight_layout(pad=0.2)
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=110, bbox_inches='tight')
    plt.close(fig)
    return f"data:image/png;base64,{base64.b64encode(buf.getvalue()).decode()}"


# ── Decision boundary helper ──────────────────────────────────────────────────

def _render_boundary_png(clf_2feat: Any, feature_x: str, feature_y: str) -> str:
    """Render decision boundary for a classifier already fitted on exactly 2 features.

    Uses all data (train + test) for scatter so points match the pairplot canvas.
    """
    xi     = _FEATURES.index(feature_x)
    yi     = _FEATURES.index(feature_y)
    X_pair = _X_all[:, [xi, yi]]   # all data — consistent with canvas scatter

    fig, ax = plt.subplots(figsize=(4.5, 3.8))
    decision_boundaries(
        clf_2feat, X_pair, _y_all,
        feature_names=[feature_x, feature_y],
        target_name='species',
        class_names=_CLASS_NAMES,
        ax=ax,
        colors={'classes': [None, None, None, _COLORS], 'tile_alpha': 0.35},
    )
    ax.axis('off')
    if ax.get_legend() is not None:
        ax.get_legend().remove()
    plt.tight_layout(pad=0)
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=90, bbox_inches='tight')
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


# ── Pydantic models ───────────────────────────────────────────────────────────

class TrainRequest(BaseModel):
    max_depth: int = 3


class DepthResult(BaseModel):
    depth:     int
    tree_src:  str
    train_acc: float
    test_acc:  float


class TrainResponse(BaseModel):
    depths:              list[DepthResult]
    feature_importances: dict[str, float]
    report:              dict


class ScatterResponse(BaseModel):
    scatter:      dict[str, list]   # feature name → float list; 'species' → int list
    class_names:  list[str]
    class_colors: list[str]


class BoundaryRequest(BaseModel):
    feature_x:  str
    feature_y:  str
    model_type: str = 'dt'   # 'dt' or 'rf'
    depth:      int = 3      # DT only


class BoundaryResponse(BaseModel):
    boundary_png: str


class RFResponse(BaseModel):
    train_acc:           float
    test_acc:            float
    feature_importances: dict[str, float]
    report:              dict


# ── Endpoints ─────────────────────────────────────────────────────────────────

@router.post('/train', response_model=TrainResponse)
def train(req: TrainRequest) -> TrainResponse:
    depths:   list[DepthResult]          = []
    last_clf: DecisionTreeClassifier | None = None

    for d in range(1, req.max_depth + 1):
        clf = DecisionTreeClassifier(max_depth=d, random_state=42)
        clf.fit(_X_train, _y_train)
        last_clf = clf

        depths.append(DepthResult(
            depth=d,
            tree_src=_tree_src(clf, compact=(d >= 4)),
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

    return TrainResponse(depths=depths, feature_importances=importances, report=report)


@router.get('/scatter', response_model=ScatterResponse)
def scatter() -> ScatterResponse:
    data: dict[str, list] = {
        f: [float(v) for v in _X_all[:, i]]
        for i, f in enumerate(_FEATURES)
    }
    data['species'] = [int(v) for v in _y_all]
    return ScatterResponse(scatter=data, class_names=_CLASS_NAMES, class_colors=_COLORS)


@router.post('/boundary', response_model=BoundaryResponse)
def boundary(req: BoundaryRequest) -> BoundaryResponse:
    xi     = _FEATURES.index(req.feature_x)
    yi     = _FEATURES.index(req.feature_y)
    X_pair = _X_train[:, [xi, yi]]

    if req.model_type == 'rf':
        clf = RandomForestClassifier(n_estimators=100, random_state=42)
    else:
        clf = DecisionTreeClassifier(max_depth=req.depth, random_state=42)
    clf.fit(X_pair, _y_train)

    return BoundaryResponse(
        boundary_png=_render_boundary_png(clf, req.feature_x, req.feature_y)
    )


@router.post('/train-rf', response_model=RFResponse)
def train_rf() -> RFResponse:
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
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
    )
