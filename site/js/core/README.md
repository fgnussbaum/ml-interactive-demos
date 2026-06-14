# Shared client-side primitives

Reusable browser-side math and helpers so demos do not each reimplement the same logic. This is the native-philosophy replacement for the old `backend/solvers/`.

Intended modules (added as demos are migrated):

- `rng.js` — seeded pseudo-random generator for synthetic datasets (category 1).
- `linalg.js` — small linear-algebra helpers (normal-equation solve, polyfit).
- `metrics.js` — silhouette, confusion matrix, precision/recall/F1.
- `csv.js` — fetch and parse a committed CSV/JSON dataset (category 2).

Keep these dependency-free and framework-free; they are plain ES modules / IIFE helpers loaded the same way as demo scripts.
