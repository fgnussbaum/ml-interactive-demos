from typing import Literal

import numpy as np
DatasetName = Literal['blobs', 'xor', 'circle', 'spiral', 'moons', 'checkerboard', 'star']

_DATA_RANGE = 6.0


def _gen_blobs(n: int, rng: np.random.Generator) -> tuple[list, list]:
    X, y = [], []
    for i in range(n):
        cls = 0 if i < n // 2 else 1
        cx = -2.5 if cls == 0 else 2.5
        dx, dy = rng.standard_normal(2)
        X.append([cx + dx * 1.2, dy * 1.2])
        y.append(cls)
    return X, y


def _gen_xor(n: int, rng: np.random.Generator) -> tuple[list, list]:
    X, y = [], []
    for _ in range(n):
        qx = 1 if rng.random() > 0.5 else -1
        qy = 1 if rng.random() > 0.5 else -1
        dx, dy = rng.standard_normal(2)
        X.append([qx * (2 + rng.random() * 2) + dx * 0.4,
                  qy * (2 + rng.random() * 2) + dy * 0.4])
        y.append(1 if qx * qy > 0 else 0)
    return X, y


def _gen_circle(n: int, rng: np.random.Generator) -> tuple[list, list]:
    X, y = [], []
    for _ in range(n):
        inner = rng.random() < 0.5
        r = rng.random() * 2.2 if inner else 3.2 + rng.random() * 2.2
        theta = rng.random() * 2 * np.pi
        nx, ny = rng.standard_normal(2)
        X.append([r * np.cos(theta) + nx * 0.15, r * np.sin(theta) + ny * 0.15])
        y.append(0 if inner else 1)
    return X, y


def _gen_spiral(n: int, rng: np.random.Generator) -> tuple[list, list]:
    X, y = [], []
    half = n // 2
    for i in range(half):
        frac = i / half
        t = frac * 3.5 * np.pi
        r = frac * _DATA_RANGE * 0.95
        nx, ny = rng.standard_normal(2)
        X.append([r * np.cos(t) + nx * 0.15, r * np.sin(t) + ny * 0.15])
        y.append(0)
        X.append([r * np.cos(t + np.pi) + nx * 0.15, r * np.sin(t + np.pi) + ny * 0.15])
        y.append(1)
    return X, y


def _gen_moons(n: int, rng: np.random.Generator) -> tuple[list, list]:
    X, y = [], []
    half = n // 2
    R, d, noise = 4.0, 1.5, 0.35
    for i in range(half):
        t = rng.random() * np.pi
        nx, ny = rng.standard_normal(2)
        X.append([-d + R * np.cos(t) + nx * noise, R * np.sin(t) + ny * noise])
        y.append(0)
    for i in range(n - half):
        t = rng.random() * np.pi
        nx, ny = rng.standard_normal(2)
        X.append([d + R * np.cos(t + np.pi) + nx * noise, -R * np.sin(t) + ny * noise])
        y.append(1)
    return X, y


def _gen_checkerboard(n: int, rng: np.random.Generator) -> tuple[list, list]:
    X, y = [], []
    cell = 4.0   # 3 cells × 4 = 12 spans [-6, 6]
    for _ in range(n):
        ci = int(rng.integers(0, 3))
        cj = int(rng.integers(0, 3))
        x = -6.0 + ci * cell + rng.random() * cell
        yv = -6.0 + cj * cell + rng.random() * cell
        X.append([x, yv])
        y.append((ci + cj) % 2)
    return X, y


def _star_polygon(outer_r: float = 5.8, inner_r: float = 2.3) -> list[list[float]]:
    """Vertices of a 5-pointed star, alternating outer/inner, tip pointing up."""
    pts = []
    for k in range(10):
        angle = np.pi / 2 + k * np.pi / 5
        r = outer_r if k % 2 == 0 else inner_r
        pts.append([r * np.cos(angle), r * np.sin(angle)])
    return pts


def _point_in_polygon(px: float, py: float, polygon: list[list[float]]) -> bool:
    """Ray-casting point-in-polygon test."""
    inside = False
    n = len(polygon)
    j = n - 1
    for i in range(n):
        xi, yi = polygon[i]
        xj, yj = polygon[j]
        if ((yi > py) != (yj > py)) and (px < (xj - xi) * (py - yi) / (yj - yi) + xi):
            inside = not inside
        j = i
    return inside


def _gen_star(n: int, rng: np.random.Generator) -> tuple[list, list]:
    poly = _star_polygon()
    inside, outside = [], []
    n_inside = int(n * 0.8)
    n_outside = n - n_inside
    while len(inside) < n_inside or len(outside) < n_outside:
        px = rng.uniform(-_DATA_RANGE, _DATA_RANGE)
        py = rng.uniform(-_DATA_RANGE, _DATA_RANGE)
        if _point_in_polygon(px, py, poly) and len(inside) < n_inside:
            inside.append([px, py])
        elif not _point_in_polygon(px, py, poly) and len(outside) < n_outside:
            outside.append([px, py])
    X = inside + outside
    y = [1] * len(inside) + [0] * len(outside)
    return X, y


_GENERATORS = {
    'blobs': _gen_blobs,
    'xor': _gen_xor,
    'circle': _gen_circle,
    'spiral': _gen_spiral,
    'moons': _gen_moons,
    'checkerboard': _gen_checkerboard,
    'star': _gen_star,
}


def get_dataset(name: DatasetName, n: int = 200) -> dict:
    """Return n points for the named 2-D binary classification dataset."""
    rng = np.random.default_rng(42)
    X, y = _GENERATORS[name](n, rng)
    return {'X': X, 'y': y}
