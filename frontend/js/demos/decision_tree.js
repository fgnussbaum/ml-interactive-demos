(function () {
  // ── Constants ─────────────────────────────────────────────────────────────
  // Class colors and names are loaded from /scatter (single source of truth in backend)
  const FEATURES = ['bill_length_mm', 'bill_depth_mm', 'flipper_length_mm', 'body_mass_g'];
  const FEATURE_LABELS = {
    bill_length_mm:    'Bill length (mm)',
    bill_depth_mm:     'Bill depth (mm)',
    flipper_length_mm: 'Flipper length (mm)',
    body_mass_g:       'Body mass (g)',
  };
  const FEAT_SHORT = {
    bill_length_mm:    'Bill length',
    bill_depth_mm:     'Bill depth',
    flipper_length_mm: 'Flipper',
    body_mass_g:       'Body mass',
  };
  const PLOTLY_CFG = { responsive: true, displayModeBar: false };
  const CELL_PX = 150;

  // ── State ─────────────────────────────────────────────────────────────────
  const state = {
    maxDepth:    1,
    data:        null,
    rfData:      null,
    rfActive:    false,
    scatter:     null,   // fetched once from /scatter
    classColors: null,   // from /scatter — single source of truth
    classNames:  null,   // from /scatter
  };

  // Tracks which cells have boundaries revealed: Set of "col:row" strings
  const dtRevealed = new Set();
  const rfRevealed = new Set();

  // ── DOM refs ──────────────────────────────────────────────────────────────
  const depthSlider = document.getElementById('dt-depth');
  const depthVal    = document.getElementById('dt-depth-val');
  const treeImg     = document.getElementById('dt-tree-img');
  const accText     = document.getElementById('dt-acc-text');
  const rfBtn       = document.getElementById('dt-rf-btn');
  const rfContent   = document.getElementById('dt-rf-content');
  const rfAccEl     = document.getElementById('dt-rf-acc');
  const rfLoading   = document.getElementById('dt-rf-loading');

  // ── Chart init guards ─────────────────────────────────────────────────────
  const ready = { importance: false, rfImportance: false };

  // ── Pairplot build ────────────────────────────────────────────────────────
  let dtPairplotBuilt = false;
  let rfPairplotBuilt = false;

  function buildPairplot(containerId, prefix) {
    const container = document.getElementById(containerId);
    container.innerHTML = '';

    for (let row = 0; row < FEATURES.length; row++) {
      for (let col = 0; col < FEATURES.length; col++) {
        const cell = document.createElement('div');

        if (row === col) {
          cell.className = 'dt-pcell dt-pcell-diag';
          cell.textContent = FEAT_SHORT[FEATURES[row]];

        } else if (row < col) {
          cell.className = 'dt-pcell dt-pcell-empty';

        } else {
          // Lower triangle: scatter + lazy boundary reveal
          cell.className = 'dt-pcell dt-pcell-active';
          cell.id = `${prefix}-cell-${col}-${row}`;

          const canvas = document.createElement('canvas');
          canvas.className = 'dt-pcell-canvas';
          canvas.width  = CELL_PX;
          canvas.height = CELL_PX;

          const mask = document.createElement('div');
          mask.className = 'dt-pcell-mask';

          const barWrap = document.createElement('div');
          barWrap.className = 'dt-interest-bar-wrap';
          barWrap.title = 'Relevance: product of the two features\' importance scores';
          const barFill = document.createElement('div');
          barFill.className = 'dt-interest-fill';
          barFill.id = `${prefix}-interest-${col}-${row}`;
          barWrap.appendChild(barFill);

          const revealBtn = document.createElement('button');
          revealBtn.className = 'dt-reveal-btn';
          revealBtn.textContent = 'Reveal boundary';
          revealBtn.addEventListener('click', () => revealCell(prefix, col, row));

          mask.appendChild(barWrap);
          mask.appendChild(revealBtn);

          const img = document.createElement('img');
          img.className = 'dt-pcell-boundary';
          img.alt = 'Decision boundary';

          const resetBtn = document.createElement('button');
          resetBtn.className = 'dt-reset-btn';
          resetBtn.textContent = '✕';
          resetBtn.title = 'Hide boundary';
          resetBtn.addEventListener('click', () => resetCell(prefix, col, row));

          cell.appendChild(canvas);
          cell.appendChild(mask);
          cell.appendChild(img);
          cell.appendChild(resetBtn);
        }

        container.appendChild(cell);
      }
    }
  }

  // ── Pairplot scatter rendering ────────────────────────────────────────────

  function renderAllScatterCells(prefix, scatter) {
    for (let row = 1; row < FEATURES.length; row++) {
      for (let col = 0; col < row; col++) {
        const cell = document.getElementById(`${prefix}-cell-${col}-${row}`);
        if (!cell) continue;
        const canvas = cell.querySelector('.dt-pcell-canvas');
        renderScatterCell(canvas, FEATURES[col], FEATURES[row], scatter);
      }
    }
  }

  function renderScatterCell(canvas, fx, fy, scatter) {
    const fxData  = scatter[fx];
    const fyData  = scatter[fy];
    const species = scatter.species;
    const ctx = canvas.getContext('2d');
    const w = canvas.width, h = canvas.height;
    const pad = 10;

    ctx.clearRect(0, 0, w, h);
    ctx.fillStyle = '#fafafa';
    ctx.fillRect(0, 0, w, h);

    let xMin = Infinity, xMax = -Infinity, yMin = Infinity, yMax = -Infinity;
    for (const v of fxData) { if (v < xMin) xMin = v; if (v > xMax) xMax = v; }
    for (const v of fyData) { if (v < yMin) yMin = v; if (v > yMax) yMax = v; }
    const xRange = xMax - xMin || 1;
    const yRange = yMax - yMin || 1;

    const toX = v => pad + (v - xMin) / xRange * (w - 2 * pad);
    const toY = v => h - pad - (v - yMin) / yRange * (h - 2 * pad);

    fxData.forEach((x, i) => {
      ctx.beginPath();
      ctx.arc(toX(x), toY(fyData[i]), 2.5, 0, 2 * Math.PI);
      ctx.fillStyle = state.classColors[species[i]] + 'bb';
      ctx.fill();
    });
  }

  // ── Interest score ────────────────────────────────────────────────────────

  function updateInterestScores(prefix, importances) {
    let maxScore = 0;
    const scores = {};
    for (let row = 1; row < FEATURES.length; row++) {
      for (let col = 0; col < row; col++) {
        const s = Math.sqrt((importances[FEATURES[col]] || 0) * (importances[FEATURES[row]] || 0));
        scores[`${col}-${row}`] = s;
        if (s > maxScore) maxScore = s;
      }
    }
    for (const [key, score] of Object.entries(scores)) {
      const norm = maxScore > 0 ? score / maxScore : 0;
      const fill = document.getElementById(`${prefix}-interest-${key}`);
      if (!fill) continue;
      fill.style.width = `${Math.round(norm * 100)}%`;
      // Opacity scales with relevance; hue stays blue
      fill.style.opacity = (0.25 + 0.75 * norm).toFixed(2);
    }
  }

  // ── Reveal / reset ────────────────────────────────────────────────────────

  async function revealCell(prefix, col, row) {
    const key  = `${col}:${row}`;
    const cell = document.getElementById(`${prefix}-cell-${col}-${row}`);
    if (!cell) return;

    const mask     = cell.querySelector('.dt-pcell-mask');
    const img      = cell.querySelector('.dt-pcell-boundary');
    const resetBtn = cell.querySelector('.dt-reset-btn');
    const revBtn   = mask.querySelector('.dt-reveal-btn');

    revBtn.textContent = 'Computing…';
    revBtn.disabled    = true;

    const body = {
      feature_x:  FEATURES[col],
      feature_y:  FEATURES[row],
      model_type: prefix === 'rf' ? 'rf' : 'dt',
    };
    if (prefix === 'dt') {
      body.depth = state.maxDepth;
    }

    try {
      const res  = await fetch('/api/decision_tree/boundary', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body),
      });
      const data = await res.json();

      img.src          = `data:image/png;base64,${data.boundary_png}`;
      img.style.display = 'block';
      mask.style.display = 'none';
      resetBtn.style.display = 'block';
      (prefix === 'dt' ? dtRevealed : rfRevealed).add(key);

    } catch (_) {
      revBtn.textContent = 'Reveal boundary';
      revBtn.disabled    = false;
    }
  }

  function resetCell(prefix, col, row) {
    const key  = `${col}:${row}`;
    const cell = document.getElementById(`${prefix}-cell-${col}-${row}`);
    if (!cell) return;
    const img      = cell.querySelector('.dt-pcell-boundary');
    const mask     = cell.querySelector('.dt-pcell-mask');
    const resetBtn = cell.querySelector('.dt-reset-btn');
    const revBtn   = mask.querySelector('.dt-reveal-btn');

    img.style.display   = 'none';
    img.src             = '';
    mask.style.display  = '';
    resetBtn.style.display = 'none';
    revBtn.textContent  = 'Reveal boundary';
    revBtn.disabled     = false;
    (prefix === 'dt' ? dtRevealed : rfRevealed).delete(key);
  }

  function clearAllRevealed(prefix) {
    const revealed = prefix === 'dt' ? dtRevealed : rfRevealed;
    for (const key of [...revealed]) {
      const [col, row] = key.split(':').map(Number);
      resetCell(prefix, col, row);
    }
  }

  // ── Event listeners ───────────────────────────────────────────────────────
  depthSlider.addEventListener('input', () => {
    state.maxDepth = +depthSlider.value;
    depthVal.textContent = state.maxDepth;
    clearAllRevealed('dt');
    fetchAndRender();
  });

  rfBtn.addEventListener('click', () => {
    state.rfActive = !state.rfActive;
    rfBtn.classList.toggle('active', state.rfActive);
    rfContent.style.display = state.rfActive ? '' : 'none';
    if (state.rfActive) {
      if (!state.rfData) fetchRF();
      else requestAnimationFrame(() => renderRF());
    }
  });

  // ── Data fetching ─────────────────────────────────────────────────────────
  async function fetchScatter() {
    const res  = await fetch('/api/decision_tree/scatter');
    const data = await res.json();
    state.scatter     = data.scatter;
    state.classColors = data.class_colors;
    state.classNames  = data.class_names;
    renderLegend();
  }

  async function fetchAndRender() {
    const res = await fetch('/api/decision_tree/train', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ max_depth: state.maxDepth }),
    });
    state.data = await res.json();
    renderAll();
    if (state.rfActive && state.rfData) renderRF();
  }

  async function fetchRF() {
    rfLoading.style.display = '';

    const res = await fetch('/api/decision_tree/train-rf', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({}),
    });
    state.rfData = await res.json();
    rfLoading.style.display = 'none';
    renderRF();
  }

  // ── Legend ────────────────────────────────────────────────────────────────
  function renderLegend() {
    const el = document.getElementById('dt-species-legend');
    if (!el) return;
    el.innerHTML = state.classNames.map((name, i) =>
      `<span class="dt-legend-item">` +
      `<span class="dt-legend-dot" style="background:${state.classColors[i]}"></span>` +
      name +
      `</span>`
    ).join('');
  }

  // ── Render ────────────────────────────────────────────────────────────────
  function renderAll() {
    if (!dtPairplotBuilt) {
      buildPairplot('dt-pairplot', 'dt');
      dtPairplotBuilt = true;
    }
    renderAllScatterCells('dt', state.scatter);
    renderDepthView();
    renderClassificationReport('dt-report-table', state.data.report);
    updateInterestScores('dt', state.data.feature_importances);
    // Defer Plotly until layout is computed (container is flex with dynamic width)
    requestAnimationFrame(() => renderImportance());
  }

  function renderDepthView() {
    const d = state.data.depths[state.maxDepth - 1];
    treeImg.src = d.tree_src;
    accText.innerHTML =
      `Train: <strong>${pct(d.train_acc)}</strong>` +
      `&ensp;&middot;&ensp;Test: <strong>${pct(d.test_acc)}</strong>`;
  }

  // ── Shared importance renderer ────────────────────────────────────────────
  // Feature order is fixed by descending DT importance so both charts are
  // directly comparable position-by-position.
  function _dtSortOrder() {
    return Object.entries(state.data.feature_importances)
      .sort(([, a], [, b]) => b - a)
      .map(([k]) => k);
  }

  function renderImportanceChart(containerId, imp, readyKey) {
    const order  = _dtSortOrder();
    const traces = [{
      x: order.map(k => imp[k] || 0),
      y: order.map(k => FEATURE_LABELS[k]),
      type: 'bar', orientation: 'h',
      marker: { color: '#4a9eff' },
    }];
    const layout = {
      margin: { l: 140, r: 16, t: 4, b: 36 },
      height: 150,
      xaxis: { title: 'Importance', range: [0, 1] },
      yaxis: { autorange: 'reversed' },
      paper_bgcolor: '#fff', plot_bgcolor: '#fff',
    };
    if (!ready[readyKey]) {
      Plotly.newPlot(containerId, traces, layout, PLOTLY_CFG);
      ready[readyKey] = true;
    } else {
      Plotly.react(containerId, traces, layout);
    }
  }

  function renderImportance() {
    renderImportanceChart('dt-importance-chart', state.data.feature_importances, 'importance');
  }

  function renderClassificationReport(containerId, report) {
    const container = document.getElementById(containerId);
    const rows = report.classes.map((r, i) => {
      const color = state.classColors[i] || '#333';
      return `<tr>
        <td style="color:${color};font-weight:600">${r.name}</td>
        <td>${r.precision.toFixed(2)}</td>
        <td>${r.recall.toFixed(2)}</td>
        <td>${r.f1.toFixed(2)}</td>
        <td>${r.support}</td>
      </tr>`;
    }).join('');
    container.innerHTML =
      `<div class="dt-imp-title">Classification report (test set)</div>` +
      `<table class="dt-report-tbl">` +
        `<thead><tr><th>Class</th><th>Precision</th><th>Recall</th><th>F1</th><th>n</th></tr></thead>` +
        `<tbody>${rows}</tbody>` +
      `</table>`;
  }

  function renderRF() {
    if (!state.rfData || !state.data) return;

    // Pairplot (build once, render scatter + interest scores)
    if (!rfPairplotBuilt) {
      buildPairplot('dt-rf-pairplot', 'rf');
      rfPairplotBuilt = true;
    }
    renderAllScatterCells('rf', state.scatter);
    updateInterestScores('rf', state.rfData.feature_importances);

    // Meta panel: acc → report → importance (mirrors single-tree sequence)
    rfAccEl.innerHTML =
      `Train: <strong>${pct(state.rfData.train_acc)}</strong>` +
      `&ensp;&middot;&ensp;Test: <strong>${pct(state.rfData.test_acc)}</strong>`;
    renderClassificationReport('dt-rf-report-table', state.rfData.report);
    requestAnimationFrame(() =>
      renderImportanceChart('dt-rf-importance-chart', state.rfData.feature_importances, 'rfImportance')
    );
  }

  // ── Utility ───────────────────────────────────────────────────────────────
  function pct(v) { return (v * 100).toFixed(1) + '%'; }

  // ── Bootstrap ─────────────────────────────────────────────────────────────
  let bootstrapped = false;

  async function bootstrap() {
    if (bootstrapped) return;
    bootstrapped = true;
    await fetchScatter();   // colors + scatter data needed before first render
    fetchAndRender();
  }

  window._decisionTreeBootstrap = bootstrap;
})();
