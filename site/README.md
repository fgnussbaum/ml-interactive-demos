# site/

The deployable static site — upload this folder to any static host; no build step required.

| Entry | Purpose |
|-------|---------|
| `index.html` | Shell page: empty nav + `<main>`; `main.js` renders everything dynamically |
| `version.ini` | Static version string shown on the start page |
| `css/` | Global stylesheets + one per-demo stylesheet, lazy-loaded on first activation |
| `js/` | `main.js` router, shared primitives in `core/`, demo IIFEs in `demos/`, vendored Plotly in `lib/` |
| `partials/` | HTML fragments for each demo, fetched and injected by `main.js` |
| `data/` | Committed JSON assets (real datasets + precomputed ML outputs) fetched at runtime |
| `img/` | Static images used by the shell or about page |
| `thumbnails/` | Demo preview images shown on the start page |
