(() => {
  const PALETTE = ['#4c78a8', '#f58518', '#54a24b', '#e45756', '#72b7b2', '#b279a2', '#ff9da6', '#9d755d'];

  function _hexToRgba(hex, alpha) {
    const r = parseInt(hex.slice(1, 3), 16);
    const g = parseInt(hex.slice(3, 5), 16);
    const b = parseInt(hex.slice(5, 7), 16);
    return `rgba(${r},${g},${b},${alpha})`;
  }

  const state = {
    dataset: 'blobs',
    k: 3,
    seed: 0,
    points: null,
    elbowData: null,
    silhouetteData: null,
    bestKElbow: null,
    bestKSil: null,
    metricsVisible: false,
    trajectory: null,
    stepIdx: -1,
    animTimer: null,
    isRunning: false,
    showVoronoi: false,
    currentInertia: null,
    currentSilhouette: null,
    initMethod: 'random',
    hasConverged: false,
  };

  // ── DOM refs ───────────────────────────────────────────────────────────────
  const elKSlider        = document.getElementById('km-k');
  const elKVal           = document.getElementById('km-k-val');
  const elBtnStep        = document.getElementById('km-btn-step');
  const elBtnRun         = document.getElementById('km-btn-run');
  const elBtnReinit      = document.getElementById('km-btn-reinit');
  const elBtnReinitPP    = document.getElementById('km-btn-reinit-pp');
  const elBtnShowMetrics = document.getElementById('km-btn-show-metrics');
  const elVoronoiToggle  = document.getElementById('km-voronoi-toggle');
  const elStepLabel      = document.getElementById('km-step-label');
  const elReinitNudge    = document.getElementById('km-reinit-nudge');
  const elMetricsPanel   = document.getElementById('km-metrics-panel');

  // ── Scatter ────────────────────────────────────────────────────────────────
  const SCATTER_LAYOUT = {
    margin: { t: 10, b: 40, l: 40, r: 10 },
    height: 460,
    xaxis: { range: [-3.5, 3.5], autorange: false, constrain: 'domain', zeroline: false, showgrid: true },
    yaxis: { range: [-3.5, 3.5], autorange: false, constrain: 'domain', zeroline: false, showgrid: true, scaleanchor: 'x', scaleratio: 1 },
    showlegend: false,
    hovermode: false,
  };

  function _buildScatterTraces(step) {
    const traces = [];

    // Voronoi background heatmap (when toggled on and k > 1)
    if (state.showVoronoi && step && step.centroids.length > 1) {
      const centroids = step.centroids;
      const k = centroids.length;
      const N = 60;
      const span = 7.0 / N;  // cell width; centers at (j+0.5)*span so cells fill exactly [-3.5, 3.5]
      const xs = Array.from({length: N}, (_, j) => -3.5 + (j + 0.5) * span);
      const ys = Array.from({length: N}, (_, i) => -3.5 + (i + 0.5) * span);
      const zRows = ys.map(y => xs.map(x => {
        let minD = Infinity, nearest = 0;
        for (let c = 0; c < k; c++) {
          const dx = x - centroids[c][0], dy = y - centroids[c][1];
          const d = dx * dx + dy * dy;
          if (d < minD) { minD = d; nearest = c; }
        }
        return nearest;
      }));
      const colorscale = [];
      for (let c = 0; c < k; c++) {
        const rgba = _hexToRgba(PALETTE[c % PALETTE.length], 0.28);
        colorscale.push([c / k, rgba], [(c + 1) / k, rgba]);
      }
      traces.push({
        type: 'heatmap',
        x: xs, y: ys, z: zRows,
        colorscale, zmin: -0.5, zmax: k - 0.5,
        showscale: false, hoverinfo: 'skip',
        xgap: 0, ygap: 0,
      });
    }

    const px = state.points.map(p => p[0]);
    const py = state.points.map(p => p[1]);

    const hasAssignments = step && step.assignments && step.assignments.length > 0;
    const colors = hasAssignments
      ? step.assignments.map(a => PALETTE[a % PALETTE.length])
      : '#cccccc';

    traces.push({
      x: px, y: py,
      mode: 'markers',
      type: 'scatter',
      marker: { color: colors, size: 7, line: { color: '#fff', width: 0.5 } },
    });

    const cx = step ? step.centroids.map(c => c[0]) : [];
    const cy = step ? step.centroids.map(c => c[1]) : [];
    const centroidColors = cx.map((_, i) => PALETTE[i % PALETTE.length]);
    traces.push({
      x: cx, y: cy,
      mode: 'markers',
      type: 'scatter',
      marker: {
        symbol: 'x-thin', size: 18,
        color: centroidColors,
        line: { color: centroidColors, width: 3 },
      },
    });

    const showLines = step && step.phase === 'assign' && hasAssignments;
    let lineX = [], lineY = [];
    if (showLines) {
      for (let i = 0; i < state.points.length; i++) {
        const c = step.centroids[step.assignments[i]];
        lineX.push(state.points[i][0], c[0], null);
        lineY.push(state.points[i][1], c[1], null);
      }
    }
    traces.push({
      x: lineX, y: lineY,
      mode: 'lines',
      type: 'scatter',
      line: { color: '#aaaaaa', width: 0.8 },
      opacity: 0.45,
      visible: showLines,
    });

    return traces;
  }

  function _syncButtons() {
    const converged = state.trajectory != null &&
      state.stepIdx >= 0 &&
      state.trajectory[state.stepIdx]?.converged === true;
    elBtnStep.disabled = converged;
    elBtnRun.disabled  = converged;
    elBtnShowMetrics.disabled = !state.hasConverged;
  }

  function renderScatterUnlabeled() {
    Plotly.react('km-scatter', _buildScatterTraces(null), SCATTER_LAYOUT, { displayModeBar: false });
    _syncButtons();
  }

  function renderStep(idx) {
    const step = state.trajectory[idx];
    Plotly.react('km-scatter', _buildScatterTraces(step), SCATTER_LAYOUT, { displayModeBar: false });
    _updateStepLabel(step);
    if (step.converged) {
      elReinitNudge.classList.remove('hidden');
      state.hasConverged = true;
    }
    _syncButtons();
  }

  function _updateStepLabel(step) {
    elStepLabel.className = 'km-step-label';
    if (step.phase === 'init') {
      elStepLabel.textContent = 'Initial centroids placed: Click Step to assign points.';
      elStepLabel.classList.add('phase-assign');
    } else if (step.phase === 'assign' && !step.converged) {
      elStepLabel.textContent = `Step ${step.iteration} · Assigning points`;
      elStepLabel.classList.add('phase-assign');
    } else if (step.phase === 'assign' && step.converged) {
      const s = step.iteration === 1 ? '' : 's';
      elStepLabel.textContent = `Converged after ${step.iteration} iteration${s}`;
      elStepLabel.classList.add('phase-converged');
    } else {
      elStepLabel.textContent = `Step ${step.iteration} · Moving centroids`;
      elStepLabel.classList.add('phase-update');
    }
  }

  // ── Metrics charts ─────────────────────────────────────────────────────────
  function _metricsChartLayout(yTitle, bestK) {
    const shapes = [{
      type: 'line', x0: state.k, x1: state.k, y0: 0, y1: 1,
      xref: 'x', yref: 'paper',
      line: { color: '#e45756', dash: 'dash', width: 1.5 },
    }];
    const annotations = [];
    if (bestK != null && bestK !== state.k) {
      shapes.push({
        type: 'line', x0: bestK, x1: bestK, y0: 0, y1: 1,
        xref: 'x', yref: 'paper',
        line: { color: '#54a24b', width: 1.5 },
      });
    }
    if (bestK != null) {
      annotations.push({
        x: bestK, y: 1, xref: 'x', yref: 'paper',
        text: 'best', showarrow: false,
        font: { size: 10, color: '#54a24b' },
        yanchor: 'bottom',
      });
    }
    return {
      margin: { t: 28, b: 50, l: 55, r: 10 },
      height: 220,
      xaxis: { title: 'k', dtick: 1 },
      yaxis: { title: yTitle },
      showlegend: false,
      shapes,
      annotations,
    };
  }

  function renderElbow() {
    const ks = [1, 2, 3, 4, 5, 6, 7, 8];
    const traces = [{
      x: ks, y: state.elbowData,
      mode: 'lines+markers',
      type: 'scatter',
      name: 'Inertia (WCSS)',
      line: { color: '#4c78a8' },
      marker: { color: '#4c78a8', size: 6 },
    }];
    const elbowLayout = _metricsChartLayout('Inertia (WCSS)', state.bestKElbow);
    if (state.currentInertia != null) {
      traces.push({
        x: [state.k], y: [state.currentInertia],
        mode: 'markers',
        type: 'scatter',
        marker: { color: '#f58518', size: 11, symbol: 'diamond', line: { color: '#fff', width: 1.5 } },
        hoverinfo: 'skip',
      });
      elbowLayout.annotations.push({
        x: 0.99, y: 0.97, xref: 'paper', yref: 'paper',
        text: '◆ your run', showarrow: false,
        font: { size: 10, color: '#f58518' },
        xanchor: 'right', yanchor: 'top',
      });
    }
    Plotly.react('km-elbow', traces, elbowLayout, { displayModeBar: false });
  }

  function renderSilhouette() {
    const allKs = [1, 2, 3, 4, 5, 6, 7, 8];
    const ks = [], vals = [];
    allKs.forEach((k, i) => {
      if (state.silhouetteData[i] != null) { ks.push(k); vals.push(state.silhouetteData[i]); }
    });
    const traces = [{
      x: ks, y: vals,
      mode: 'lines+markers',
      type: 'scatter',
      name: 'Silhouette',
      line: { color: '#4c78a8' },
      marker: { color: '#4c78a8', size: 6 },
    }];
    const silLayout = _metricsChartLayout('Silhouette score', state.bestKSil);
    silLayout.shapes.push({ type: 'line', x0: 2, x1: 8, y0: 0.5, y1: 0.5,
      xref: 'x', yref: 'y', line: { color: '#aaaaaa', dash: 'dot', width: 1 } });
    if (state.currentSilhouette != null) {
      traces.push({
        x: [state.k], y: [state.currentSilhouette],
        mode: 'markers',
        type: 'scatter',
        marker: { color: '#f58518', size: 11, symbol: 'diamond', line: { color: '#fff', width: 1.5 } },
        hoverinfo: 'skip',
      });
      silLayout.annotations.push({
        x: 0.99, y: 0.97, xref: 'paper', yref: 'paper',
        text: '◆ your run', showarrow: false,
        font: { size: 10, color: '#f58518' },
        xanchor: 'right', yanchor: 'top',
      });
    }
    Plotly.react('km-silhouette', traces, silLayout, { displayModeBar: false });
  }

  function updateMetricsSummary() {
    const el = document.getElementById('km-metrics-summary');
    if (!el || !state.bestKElbow || !state.bestKSil) return;
    const agree = state.bestKElbow === state.bestKSil;
    let text = agree
      ? `Both metrics suggest <strong>k&nbsp;=&nbsp;${state.bestKElbow}</strong>.`
      : `Elbow suggests <strong>k&nbsp;=&nbsp;${state.bestKElbow}</strong>&nbsp;&middot;&nbsp;`
        + `Silhouette suggests <strong>k&nbsp;=&nbsp;${state.bestKSil}</strong>.`;
    text += `&nbsp; You selected k&nbsp;=&nbsp;${state.k}`;
    if (state.currentInertia != null || state.currentSilhouette != null) {
      text += '&nbsp;and&nbsp;your run yielded:';
      if (state.currentInertia != null)    text += `&nbsp;Inertia&nbsp;<strong>${state.currentInertia.toFixed(1)}</strong>`;
      if (state.currentSilhouette != null) text += `&nbsp;&middot;&nbsp;Silhouette&nbsp;<strong>${state.currentSilhouette.toFixed(2)}</strong>`;
    }
    text += '.';
    el.innerHTML = text;
  }

  function updateMetricsMarker() {
    if (!state.metricsVisible || !state.elbowData) return;
    renderElbow();
    renderSilhouette();
    updateMetricsSummary();
  }

  // ── K-means (client-side port of the old /run endpoint) ─────────────────────
  function _assign(X, cents) {
    return X.map(p => {
      let best = 0, bd = Infinity;
      for (let c = 0; c < cents.length; c++) {
        const dx = p[0] - cents[c][0], dy = p[1] - cents[c][1];
        const d = dx * dx + dy * dy;
        if (d < bd) { bd = d; best = c; }
      }
      return best;
    });
  }
  function _update(X, asn, k, prev) {
    const cents = prev.map(c => c.slice());
    for (let c = 0; c < k; c++) {
      let sx = 0, sy = 0, n = 0;
      for (let i = 0; i < X.length; i++) if (asn[i] === c) { sx += X[i][0]; sy += X[i][1]; n++; }
      if (n > 0) cents[c] = [sx / n, sy / n];   // empty cluster keeps previous centroid
    }
    return cents;
  }
  function _randomInit(X, k, rng) {
    const used = new Set(), idx = [];
    while (idx.length < k) {
      const j = Math.floor(rng.uniform(0, X.length));
      if (!used.has(j)) { used.add(j); idx.push(j); }
    }
    return idx.map(i => X[i].slice());
  }
  function _ppInit(X, k, rng) {
    const n = X.length;
    const cents = [X[Math.floor(rng.uniform(0, n))].slice()];
    for (let c = 1; c < k; c++) {
      const d2 = X.map(p => {
        let m = Infinity;
        for (const ct of cents) { const dx = p[0] - ct[0], dy = p[1] - ct[1]; const d = dx * dx + dy * dy; if (d < m) m = d; }
        return m;
      });
      const sum = d2.reduce((a, b) => a + b, 0);
      let r = rng.uniform(0, 1) * sum, acc = 0, pick = n - 1;
      for (let i = 0; i < n; i++) { acc += d2[i]; if (acc >= r) { pick = i; break; } }
      cents.push(X[pick].slice());
    }
    return cents;
  }
  function _arrEq(a, b) {
    if (a.length !== b.length) return false;
    for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return false;
    return true;
  }
  function computeTrajectory(X, k, seed, initMethod) {
    const rng = makeRng(seed);
    let cents = initMethod === 'kmeans++' ? _ppInit(X, k, rng) : _randomInit(X, k, rng);
    const traj = [{ phase: 'init', iteration: 0, centroids: cents.map(c => c.slice()), assignments: [], converged: false }];
    let prev = null;
    for (let it = 1; it <= 50; it++) {
      const asn = _assign(X, cents);
      const converged = prev !== null && _arrEq(asn, prev);
      traj.push({ phase: 'assign', iteration: it, centroids: cents.map(c => c.slice()), assignments: asn.slice(), converged });
      if (converged) break;
      cents = _update(X, asn, k, cents);
      traj.push({ phase: 'update', iteration: it, centroids: cents.map(c => c.slice()), assignments: asn.slice(), converged: false });
      prev = asn;
    }
    return traj;
  }
  function _inertia(X, asn, cents) {
    let s = 0;
    for (let i = 0; i < X.length; i++) { const c = cents[asn[i]]; const dx = X[i][0] - c[0], dy = X[i][1] - c[1]; s += dx * dx + dy * dy; }
    return s;
  }

  // ── Data + run ──────────────────────────────────────────────────────────────
  let _allInit = null;  // committed /init data per dataset, fetched once
  async function loadDataset() {
    if (!_allInit) _allInit = await getJSON('data/kmeans.json');
    const data = _allInit[state.dataset];
    state.points           = data.points;
    state.elbowData        = data.elbow_inertia;
    state.silhouetteData   = data.silhouette_scores;
    state.bestKElbow       = data.best_k_elbow;
    state.bestKSil         = data.best_k_silhouette;
    state.trajectory       = null;
    state.stepIdx          = -1;
    state.seed             = 0;
    state.initMethod       = 'random';
    state.currentInertia   = null;
    state.currentSilhouette = null;
    state.hasConverged     = false;
    if (state.metricsVisible) {
      state.metricsVisible = false;
      elMetricsPanel.classList.add('hidden');
      elBtnShowMetrics.classList.remove('hidden');
    }
    renderScatterUnlabeled();
    elStepLabel.className = 'km-step-label';
    elStepLabel.textContent = 'Click Initialize/Step to place initial centroids.';
    elReinitNudge.classList.add('hidden');
  }

  function loadTrajectory() {
    const traj = computeTrajectory(state.points, state.k, state.seed, state.initMethod);
    state.trajectory = traj;
    state.stepIdx    = 0;
    const final = traj[traj.length - 1];
    const asn = final.assignments;
    let inertia = null, sil = null;
    if (asn && asn.length) {
      inertia = _inertia(state.points, asn, final.centroids);
      if (state.k >= 2 && new Set(asn).size >= 2) sil = silhouetteScore(state.points, asn);
    }
    state.currentInertia    = inertia;
    state.currentSilhouette = sil;
  }

  // ── Animation ──────────────────────────────────────────────────────────────
  function stopAnimation() {
    if (state.animTimer) { clearTimeout(state.animTimer); state.animTimer = null; }
    state.isRunning = false;
    elBtnRun.textContent = 'Run';
  }

  function scheduleNext() {
    if (!state.isRunning || !state.trajectory) return;
    if (state.stepIdx >= state.trajectory.length - 1) { stopAnimation(); return; }
    state.stepIdx++;
    renderStep(state.stepIdx);
    if (state.trajectory[state.stepIdx].converged) {
      stopAnimation();
      updateMetricsMarker();
      return;
    }
    state.animTimer = setTimeout(scheduleNext, 300);
  }

  // ── Event handlers ─────────────────────────────────────────────────────────
  document.getElementById('km-dataset').addEventListener('change', e => {
    stopAnimation();
    state.dataset = e.target.value;
    loadDataset();
  });

  elKSlider.addEventListener('input', () => {
    state.k = parseInt(elKSlider.value, 10);
    elKVal.textContent = state.k;
    stopAnimation();
    state.trajectory        = null;
    state.stepIdx           = -1;
    state.currentInertia    = null;
    state.currentSilhouette = null;
    state.hasConverged      = false;
    if (state.points) renderScatterUnlabeled();
    elStepLabel.className = 'km-step-label';
    elStepLabel.textContent = 'Click Initialize/Step to place initial centroids.';
    updateMetricsMarker();
  });

  elBtnStep.addEventListener('click', async () => {
    stopAnimation();
    if (!state.points) return;

    if (!state.trajectory) {
      await loadTrajectory();
      renderStep(0);
      updateMetricsMarker();
      return;
    }

    if (state.stepIdx >= state.trajectory.length - 1) return;
    if (state.trajectory[state.stepIdx].converged) return;

    state.stepIdx++;
    renderStep(state.stepIdx);
    if (state.trajectory[state.stepIdx].converged) {
      updateMetricsMarker();
    }
  });

  elBtnRun.addEventListener('click', async () => {
    if (state.isRunning) { stopAnimation(); return; }
    if (!state.points) return;

    if (!state.trajectory) {
      await loadTrajectory();
      renderStep(0);
      updateMetricsMarker();
      state.isRunning = true;
      elBtnRun.textContent = 'Stop';
      state.animTimer = setTimeout(scheduleNext, 500);
      return;
    }

    if (state.stepIdx >= state.trajectory.length - 1) return;
    if (state.trajectory[state.stepIdx].converged) return;

    state.isRunning = true;
    elBtnRun.textContent = 'Stop';
    state.animTimer = setTimeout(scheduleNext, 0);
  });

  elBtnReinit.addEventListener('click', async () => {
    stopAnimation();
    if (!state.points) return;
    state.seed++;
    state.initMethod = 'random';
    await loadTrajectory();
    renderStep(0);
    updateMetricsMarker();
  });

  elBtnReinitPP.addEventListener('click', async () => {
    stopAnimation();
    if (!state.points) return;
    state.seed++;
    state.initMethod = 'kmeans++';
    await loadTrajectory();
    renderStep(0);
    updateMetricsMarker();
  });

  elVoronoiToggle.addEventListener('change', () => {
    state.showVoronoi = elVoronoiToggle.checked;
    if (state.trajectory && state.stepIdx >= 0) {
      renderStep(state.stepIdx);
    } else if (state.points) {
      renderScatterUnlabeled();
    }
  });

  elBtnShowMetrics.addEventListener('click', () => {
    if (state.metricsVisible) return;
    state.metricsVisible = true;
    elMetricsPanel.classList.remove('hidden');
    elBtnShowMetrics.classList.add('hidden');
    renderElbow();
    renderSilhouette();
    updateMetricsSummary();
  });

  // ── Bootstrap ──────────────────────────────────────────────────────────────
  registerDemo('kmeans', { bootstrap: () => {
    if (!state.points) loadDataset();
  } });
})();
