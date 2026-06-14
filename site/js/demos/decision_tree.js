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
  const CELL_PX = 140;
  // All 6 lower-triangle feature pairs in row-major order for 2×3 grid
  const PAIRS = [[0,1],[0,2],[0,3],[1,2],[1,3],[2,3]];

  // ── State ─────────────────────────────────────────────────────────────────
  const state = {
    maxDepth:    1,
    data:        null,
    rfData:      null,
    scatter:     null,   // fetched once from /scatter
    classColors: null,   // from /scatter — single source of truth
    classNames:  null,   // from /scatter
    islandNames: null,   // from /scatter
    boundsPair:  null,   // index into PAIRS, or null
  };

  // ── DOM refs ──────────────────────────────────────────────────────────────
  const depthSlider = document.getElementById('dt-depth');
  const depthVal    = document.getElementById('dt-depth-val');
  const treeSvgEl   = document.getElementById('dt-tree-svg');
  const accText     = document.getElementById('dt-acc-text');
  const rfBtn           = document.getElementById('dt-rf-btn');
  const rfContent       = document.getElementById('dt-rf-content');
  const rfLoading       = document.getElementById('dt-rf-loading');
  const cmpDepthEl      = document.getElementById('dt-cmp-depth');
  const cmpDtAcc        = document.getElementById('dt-cmp-dt-acc');
  const cmpRfAcc        = document.getElementById('dt-cmp-rf-acc');
  const dtEdaToggle     = document.getElementById('dt-eda-toggle');
  const dtEdaContent    = document.getElementById('dt-eda-content');
  const dtBoundsPanel    = document.getElementById('dt-bounds-panel');
  const dtBoundsBtn      = document.getElementById('dt-bounds-btn');
  const dtBoundsContent  = document.getElementById('dt-bounds-content');
  const boundsSelect     = document.getElementById('dt-bounds-pair');
  const boundsDtDepthEl  = document.getElementById('dt-bounds-depth');
  const simpsonBtn       = document.getElementById('dt-simpson-btn');
  const nodeTooltip      = document.getElementById('dt-node-tooltip');

  // ── Chart init guards ─────────────────────────────────────────────────────
  const ready = { cmpDtImp: false, cmpRfImp: false, rfGrid: false, boundsDt: false, boundsRf: false };
  let edaBuilt       = false;
  let edaLinesShown  = false;
  let edaScatterTraces = [];
  let edaLineTraces    = [];
  let edaSpeciesLayout = null;

  // ── Committed data ─────────────────────────────────────────────────────────
  let DATA = null, BOUNDS = null;

  function populateBoundsDropdown() {
    const placeholder = document.createElement('option');
    placeholder.value    = '';
    placeholder.disabled = true;
    placeholder.selected = true;
    placeholder.textContent = '— select pair —';
    boundsSelect.appendChild(placeholder);
    PAIRS.forEach(([c, r], i) => {
      const opt = document.createElement('option');
      opt.value = i;
      opt.textContent = `${FEAT_SHORT[FEATURES[c]]} vs ${FEAT_SHORT[FEATURES[r]]}`;
      boundsSelect.appendChild(opt);
    });
  }

  function _hexToRgba(hex, alpha) {
    const r = parseInt(hex.slice(1, 3), 16);
    const g = parseInt(hex.slice(3, 5), 16);
    const b = parseInt(hex.slice(5, 7), 16);
    return `rgba(${r},${g},${b},${alpha})`;
  }

  // Discrete class colorscale for a heatmap (one flat band per class).
  function _classColorscale(alpha) {
    const k = state.classNames.length;
    const cs = [];
    for (let c = 0; c < k; c++) {
      const rgba = _hexToRgba(state.classColors[c], alpha);
      cs.push([c / k, rgba], [(c + 1) / k, rgba]);
    }
    return cs;
  }

  // Decode a row-major class-index string into a 2-D z grid.
  function _parseGrid(flat, n) {
    const z = [];
    for (let i = 0; i < n; i++) {
      const rowArr = new Array(n);
      for (let j = 0; j < n; j++) rowArr[j] = flat.charCodeAt(i * n + j) - 48;
      z.push(rowArr);
    }
    return z;
  }

  function renderBoundaryPlot(divId, readyKey, flat, gx, gy, colX, colY) {
    const n = gx.length;
    const k = state.classNames.length;
    const heat = {
      type: 'heatmap', x: gx, y: gy, z: _parseGrid(flat, n),
      colorscale: _classColorscale(0.32), zmin: -0.5, zmax: k - 0.5,
      showscale: false, hoverinfo: 'skip', zsmooth: false,
    };
    const sp = state.scatter.species;
    const pts = {
      type: 'scatter', mode: 'markers',
      x: state.scatter[FEATURES[colX]], y: state.scatter[FEATURES[colY]],
      marker: { color: sp.map(s => state.classColors[s]), size: 5, line: { color: '#fff', width: 0.5 } },
      hoverinfo: 'skip', showlegend: false,
    };
    const layout = {
      margin: { l: 48, r: 10, t: 6, b: 42 }, height: 300,
      xaxis: { title: FEAT_SHORT[FEATURES[colX]], range: [gx[0], gx[n - 1]] },
      yaxis: { title: FEAT_SHORT[FEATURES[colY]], range: [gy[0], gy[n - 1]] },
      showlegend: false, paper_bgcolor: '#fff', plot_bgcolor: '#fff',
    };
    if (!ready[readyKey]) {
      Plotly.newPlot(divId, [heat, pts], layout, { displayModeBar: false });
      ready[readyKey] = true;
      // Panel was just revealed; remeasure once layout settles so the plot
      // picks up the real container width.
      requestAnimationFrame(() => requestAnimationFrame(() => Plotly.Plots.resize(divId)));
    } else {
      Plotly.react(divId, [heat, pts], layout, { displayModeBar: false });
    }
  }

  function fetchBoundary(dtOnly = false) {
    if (state.boundsPair === null) return;
    const [col, row] = PAIRS[state.boundsPair];
    boundsDtDepthEl.textContent = state.maxDepth;
    const b = BOUNDS.data[state.boundsPair];
    renderBoundaryPlot('dt-bounds-dt-plot', 'boundsDt', b.dt[state.maxDepth - 1], b.gx, b.gy, col, row);
    if (!dtOnly) renderBoundaryPlot('dt-bounds-rf-plot', 'boundsRf', b.rf, b.gx, b.gy, col, row);
  }

  // ── SVG tree node tooltip (delegated; survives innerHTML swaps) ──────────
  treeSvgEl.addEventListener('mousemove', e => {
    const g = e.target.closest('[data-tooltip]');
    if (g) {
      nodeTooltip.innerHTML = g.dataset.tooltip.split('\n')
        .map(l => `<div>${l}</div>`).join('');
      nodeTooltip.style.display = 'block';
      nodeTooltip.style.left = (e.clientX + 14) + 'px';
      nodeTooltip.style.top  = (e.clientY - 8)  + 'px';
    } else {
      nodeTooltip.style.display = 'none';
    }
  });
  treeSvgEl.addEventListener('mouseleave', () => { nodeTooltip.style.display = 'none'; });

  // ── Event listeners ───────────────────────────────────────────────────────
  depthSlider.addEventListener('input', () => {
    state.maxDepth = +depthSlider.value;
    depthVal.textContent = state.maxDepth;
    fetchAndRender();
    if (dtBoundsContent.style.display !== 'none' && state.boundsPair !== null) {
      fetchBoundary(true);  // RF boundary is depth-independent, skip re-render
    }
  });

  dtEdaToggle.addEventListener('click', () => {
    const open = dtEdaContent.style.display === 'none';
    dtEdaContent.style.display = open ? '' : 'none';
    dtEdaToggle.textContent = open ? 'Hide ▲' : 'Show ▼';
    if (open && !edaBuilt && state.scatter) requestAnimationFrame(() => renderEdaCharts());
  });

  rfBtn.addEventListener('click', () => {
    rfContent.style.display = '';
    rfBtn.style.display = 'none';
    dtBoundsPanel.style.display = '';
    dtBoundsBtn.disabled = false;
    if (!state.rfData) fetchRF();
    else requestAnimationFrame(() => renderRF());
  }, { once: true });

  simpsonBtn.addEventListener('click', () => {
    edaLinesShown = !edaLinesShown;
    simpsonBtn.classList.toggle('active', edaLinesShown);
    if (edaBuilt) {
      Plotly.react('dt-eda-species',
        edaLinesShown ? [...edaScatterTraces, ...edaLineTraces] : edaScatterTraces,
        edaSpeciesLayout);
    }
  });

  dtBoundsBtn.addEventListener('click', () => {
    dtBoundsContent.style.display = '';
    dtBoundsBtn.style.display = 'none';
    // Default: Bill length vs Flipper (PAIRS index 1 = [0,2])
    boundsSelect.value = '1';
    state.boundsPair   = 1;
    // Defer one frame so the just-revealed panel has laid out before Plotly
    // measures the container width (otherwise the plots render at zero width).
    requestAnimationFrame(() => fetchBoundary(false));
  }, { once: true });

  boundsSelect.addEventListener('change', () => {
    state.boundsPair = +boundsSelect.value;
    fetchBoundary();
  });

  // ── Data (committed; computed offline by tools/gen_decision_tree.py) ────────
  async function fetchScatter() {
    if (!DATA) DATA = await getJSON('data/decision_tree.json');
    BOUNDS = DATA.boundaries;
    const s = DATA.scatter;
    state.scatter     = s.scatter;
    state.classColors = s.class_colors;
    state.classNames  = s.class_names;
    state.islandNames = s.island_names;
    renderLegend();
  }

  // Reconstruct the old /train(max_depth) response from the per-depth table:
  // depths 1..maxDepth for the tree view, plus the deepest depth's stats.
  function fetchAndRender() {
    const d  = state.maxDepth;
    const bd = DATA.byDepth[d];
    state.data = {
      depths: Array.from({ length: d }, (_, i) => {
        const e = DATA.byDepth[i + 1];
        return { depth: i + 1, tree_src: e.tree_src, train_acc: e.train_acc, test_acc: e.test_acc };
      }),
      feature_importances:    bd.feature_importances,
      report:                 bd.report,
      train_confusion_matrix: bd.train_confusion_matrix,
      test_confusion_matrix:  bd.test_confusion_matrix,
    };
    renderAll();
    if (state.rfData) renderRF();
  }

  function fetchRF() {
    state.rfData = DATA.rf;
    renderRF();
  }

  // ── EDA charts (Panel 0, rendered once after scatter fetch) ──────────────

  function linreg(xs, ys) {
    const n = xs.length;
    const mx = xs.reduce((a, b) => a + b, 0) / n;
    const my = ys.reduce((a, b) => a + b, 0) / n;
    let num = 0, den = 0;
    for (let i = 0; i < n; i++) {
      num += (xs[i] - mx) * (ys[i] - my);
      den += (xs[i] - mx) * (xs[i] - mx);
    }
    const slope = den > 0 ? num / den : 0;
    return { slope, intercept: my - slope * mx };
  }

  function renderEdaCharts() {
    if (edaBuilt) return;
    edaBuilt = true;
    renderEdaIsland();
    renderEdaSpecies();
  }

  function renderEdaIsland() {
    const isl    = state.scatter.island;
    const sp     = state.scatter.species;
    const iNames = state.islandNames;
    const count  = iNames.map(() => state.classNames.map(() => 0));
    isl.forEach((ii, k) => count[ii][sp[k]]++);

    const traces = state.classNames.map((name, si) => ({
      x:      iNames,
      y:      iNames.map((_, ii) => count[ii][si]),
      name,
      type:   'bar',
      marker: { color: state.classColors[si] },
    }));

    Plotly.newPlot('dt-eda-island', traces, {
      barmode: 'group',
      margin:  { l: 44, r: 12, t: 32, b: 44 },
      height:  280,
      title:   { text: 'Species by island', font: { size: 12 }, x: 0.5 },
      xaxis:   { title: { text: 'Island', font: { size: 11 } } },
      yaxis:   { title: { text: 'Count',  font: { size: 11 } } },
      showlegend: true,
      legend: { x: 0.99, y: 0.99, xanchor: 'right', yanchor: 'top',
                font: { size: 10 }, bgcolor: 'rgba(255,255,255,0.85)',
                bordercolor: '#ddd', borderwidth: 1 },
      paper_bgcolor: '#fff',
      plot_bgcolor:  '#fff',
    }, PLOTLY_CFG);
  }

  function renderEdaSpecies() {
    const scatter = state.scatter;

    // Group by species
    const groups = state.classNames.map(() => ({ xs: [], ys: [] }));
    scatter.species.forEach((si, k) => {
      groups[si].xs.push(scatter.bill_length_mm[k]);
      groups[si].ys.push(scatter.bill_depth_mm[k]);
    });

    edaScatterTraces = groups.map((g, si) => ({
      x: g.xs, y: g.ys, mode: 'markers', type: 'scatter',
      name: state.classNames[si],
      marker: { color: state.classColors[si], size: 5, opacity: 0.6 },
      showlegend: false,
    }));

    // Global regression line (negative marginal slope)
    const allXs = scatter.bill_length_mm;
    const allYs = scatter.bill_depth_mm;
    const { slope: gs, intercept: gi } = linreg(allXs, allYs);
    const xMinAll = Math.min(...allXs), xMaxAll = Math.max(...allXs);

    // Per-species lines + global line (all hidden until Simpson button clicked)
    edaLineTraces = [
      {
        x: [xMinAll, xMaxAll],
        y: [gs * xMinAll + gi, gs * xMaxAll + gi],
        mode: 'lines', type: 'scatter',
        line: { color: '#888', width: 1.8, dash: 'dot' },
        showlegend: false,
      },
      ...groups.map((g, si) => {
        const { slope, intercept } = linreg(g.xs, g.ys);
        const xMin = Math.min(...g.xs), xMax = Math.max(...g.xs);
        return {
          x: [xMin, xMax],
          y: [slope * xMin + intercept, slope * xMax + intercept],
          mode: 'lines', type: 'scatter',
          line: { color: state.classColors[si], width: 1.8 },
          showlegend: false,
        };
      }),
    ];

    edaSpeciesLayout = {
      margin: { l: 54, r: 12, t: 32, b: 44 },
      height: 280,
      title:  { text: 'Bill depth vs length — within species', font: { size: 12 }, x: 0.5 },
      xaxis:  { title: { text: 'Bill length (mm)', font: { size: 11 } } },
      yaxis:  { title: { text: 'Bill depth (mm)',  font: { size: 11 } } },
      paper_bgcolor: '#fff',
      plot_bgcolor:  '#fff',
    };

    Plotly.newPlot('dt-eda-species', edaScatterTraces, edaSpeciesLayout, PLOTLY_CFG);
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
    renderDepthView();
    renderCMs(state.data.train_confusion_matrix, state.data.test_confusion_matrix);
    if (state.rfData) renderComparisonCols();
  }

  function renderCMs(trainCm, testCm) {
    _buildCMTable('dt-cm-train', trainCm);
    _buildCMTable('dt-cm-test',  testCm);
  }

  function _buildCMTable(containerId, cm) {
    const names  = state.classNames;
    const colors = state.classColors;
    const n      = cm.length;
    const colHead = names.map(name => `<th>${name}</th>`).join('');
    const rows = cm.map((row, i) => {
      const rowSum = row.reduce((a, b) => a + b, 0);
      const hex    = colors[i];
      const hr = parseInt(hex.slice(1, 3), 16);
      const hg = parseInt(hex.slice(3, 5), 16);
      const hb = parseInt(hex.slice(5, 7), 16);
      const cells = row.map(v => {
        const t   = rowSum > 0 ? v / rowSum : 0;
        const r   = Math.round(255 + (hr - 255) * t);
        const g   = Math.round(255 + (hg - 255) * t);
        const b   = Math.round(255 + (hb - 255) * t);
        const fg  = (0.299 * r + 0.587 * g + 0.114 * b) < 140 ? '#fff' : '#222';
        return `<td style="background:rgb(${r},${g},${b});color:${fg}">${v}</td>`;
      }).join('');
      return `<tr><th style="color:${hex}">${names[i]}</th>${cells}</tr>`;
    }).join('');
    document.getElementById(containerId).innerHTML =
      `<table class="dt-cm-tbl">` +
      `<thead><tr><th></th>${colHead}</tr></thead>` +
      `<tbody>${rows}</tbody>` +
      `</table>`;
  }

  function renderDepthView() {
    const d = state.data.depths[state.maxDepth - 1];
    treeSvgEl.innerHTML = d.tree_src;
    accText.innerHTML =
      `Train: <strong>${pct(d.train_acc)}</strong>` +
      `&ensp;&middot;&ensp;Test: <strong>${pct(d.test_acc)}</strong>`;
  }

  // Feature order fixed by descending DT importance so both comparison charts align
  function _dtSortOrder() {
    return Object.entries(state.data.feature_importances)
      .sort(([, a], [, b]) => b - a)
      .map(([k]) => k);
  }

  function renderCompactImportance(containerId, imp, readyKey) {
    const order  = _dtSortOrder();
    const traces = [{
      x: order.map(k => imp[k] || 0),
      y: order.map(k => FEAT_SHORT[k]),
      type: 'bar', orientation: 'h',
      marker: { color: '#4a9eff' },
    }];
    const layout = {
      margin: { l: 76, r: 8, t: 4, b: 36 },
      height: 140,
      xaxis: { title: { text: 'Importance', font: { size: 10 } }, range: [0, 1], tickfont: { size: 9 } },
      yaxis: { autorange: 'reversed', tickfont: { size: 10 } },
      paper_bgcolor: '#fff', plot_bgcolor: '#fff',
    };
    if (!ready[readyKey]) {
      Plotly.newPlot(containerId, traces, layout, PLOTLY_CFG);
      ready[readyKey] = true;
    } else {
      Plotly.react(containerId, traces, layout);
    }
  }

  function renderComparisonCols() {
    if (!state.data || !state.rfData) return;
    const d = state.data.depths[state.maxDepth - 1];
    cmpDepthEl.textContent = state.maxDepth;
    cmpDtAcc.innerHTML =
      `Train: <strong>${pct(d.train_acc)}</strong>` +
      `&ensp;&middot;&ensp;Test: <strong>${pct(d.test_acc)}</strong>`;
    cmpRfAcc.innerHTML =
      `Train: <strong>${pct(state.rfData.train_acc)}</strong>` +
      `&ensp;&middot;&ensp;Test: <strong>${pct(state.rfData.test_acc)}</strong>`;
    renderClassificationReport('dt-cmp-dt-report', state.data.report, true);
    renderClassificationReport('dt-cmp-rf-report', state.rfData.report, true);
    requestAnimationFrame(() => {
      renderCompactImportance('dt-cmp-dt-imp', state.data.feature_importances, 'cmpDtImp');
      renderCompactImportance('dt-cmp-rf-imp', state.rfData.feature_importances, 'cmpRfImp');
    });
  }

  function renderClassificationReport(containerId, report, compact = false) {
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
    const cls = compact ? ' dt-report-tbl--compact' : '';
    const head = compact
      ? '<th>Class</th><th>Prec</th><th>Rec</th><th>F1</th><th>n</th>'
      : '<th>Class</th><th>Precision</th><th>Recall</th><th>F1</th><th>n</th>';
    const title = compact ? '' : `<div class="dt-imp-title">Classification report (held-out set)</div>`;
    container.innerHTML =
      title +
      `<table class="dt-report-tbl${cls}">` +
        `<thead><tr>${head}</tr></thead>` +
        `<tbody>${rows}</tbody>` +
      `</table>`;
  }

  function renderForestGrid() {
    const grid = state.rfData.forest_grid;
    const trace = {
      x: grid.map(p => p.x),
      y: grid.map(p => p.y),
      mode: 'markers',
      type: 'scatter',
      marker: {
        size:       grid.map(p => p.size),
        color:      grid.map(p => p.oob_acc),
        colorscale: [[0, '#d4ead9'], [0.5, '#2e8b57'], [1, '#00662c']],
        cmin:       Math.min(...grid.map(p => p.oob_acc)),
        cmax:       Math.max(...grid.map(p => p.oob_acc)),
        colorbar: {
          x:         0.84,
          xanchor:   'left',
          y:         0.02,
          yanchor:   'bottom',
          len:       0.44,
          thickness: 10,
          title:     { text: 'OOB acc', side: 'top', font: { size: 9 } },
          tickfont:  { size: 8 },
          tickformat: '.0%',
          bgcolor:   'rgba(255,255,255,0.82)',
          bordercolor: '#ddd',
          borderwidth: 1,
        },
        line:    { color: '#004d1f', width: 0.5 },
        opacity: 0.88,
      },
      hovertemplate:
        'Leaves: %{customdata[0]}<br>' +
        'Depth: %{customdata[1]}<br>' +
        'OOB: %{customdata[2]}<br>' +
        'Features: %{customdata[3]}' +
        '<extra></extra>',
      customdata: grid.map(p => [
        p.n_leaves,
        p.max_depth,
        (p.oob_acc * 100).toFixed(1) + '%',
        p.n_features,
      ]),
    };
    const layout = {
      height: 340,
      margin: { l: 10, r: 20, t: 36, b: 10 },
      title:  { text: '100 trees · color = OOB · size = leaves', font: { size: 11 }, x: 0.5 },
      xaxis:  { visible: false, range: [-0.65, 9.65] },
      yaxis:  { visible: false, range: [9.65, -0.65] },
      paper_bgcolor: '#fff',
      plot_bgcolor:  '#fff',
      hovermode: 'closest',
    };
    if (!ready.rfGrid) {
      Plotly.newPlot('dt-rf-grid', [trace], layout, PLOTLY_CFG);
      ready.rfGrid = true;
      // Flex layout may not have settled on first paint; force a remeasure
      requestAnimationFrame(() => requestAnimationFrame(() => Plotly.Plots.resize('dt-rf-grid')));
    } else {
      Plotly.react('dt-rf-grid', [trace], layout);
    }
  }

  function renderRF() {
    if (!state.rfData || !state.data) return;
    requestAnimationFrame(() => renderForestGrid());
    renderComparisonCols();
  }

  // ── Utility ───────────────────────────────────────────────────────────────
  function pct(v) { return (v * 100).toFixed(1) + '%'; }

  // ── Bootstrap ─────────────────────────────────────────────────────────────
  let bootstrapped = false;

  async function bootstrap() {
    if (bootstrapped) return;
    bootstrapped = true;
    populateBoundsDropdown();
    await fetchScatter();   // colors + scatter data needed before first render
    fetchAndRender();
  }

  registerDemo('decision_tree', { bootstrap });
})();
