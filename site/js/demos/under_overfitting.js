(function () {
  // ── Constants ─────────────────────────────────────────────────────────────
  const C = {
    train:     '#4682b4',
    test:      '#e07b39',
    true_fn:   '#999',
    fit:       '#cc2222',
    rmse_train:'#4682b4',
    rmse_test: '#e07b39',
    marker:    '#bbb',
  };

  // ── State ─────────────────────────────────────────────────────────────────
  const state = {
    scenario: 'cubic',
    splitPct: 50,
    degree: 1,
    showTest: false,
    showVariability: false,
    revealed: false,
    data: null,
    variabilityData: null,
  };

  // ── DOM refs ──────────────────────────────────────────────────────────────
  const scenarioSel   = document.getElementById('of-scenario');
  const nSlider       = document.getElementById('of-n');
  const nVal          = document.getElementById('of-n-val');
  const degreeSlider  = document.getElementById('of-degree');
  const degreeVal     = document.getElementById('of-degree-val');
  const testToggle    = document.getElementById('of-test-toggle');
  const nudge         = document.getElementById('of-nudge');
  const mainRmse      = document.getElementById('of-main-rmse');
  const placeholder   = document.getElementById('of-panel-best-placeholder');
  const bestTitle     = document.getElementById('of-panel-best-title');
  const bvBtn         = document.getElementById('of-bv-btn');
  const bvPanel       = document.getElementById('of-bv-panel');
  const revealSection = document.getElementById('of-reveal-section');

  // ── Chart init guards ─────────────────────────────────────────────────────
  const ready = { main: false, rmse: false, underfit: false, best: false, overfit: false, bv: false };

  // ── Event listeners ───────────────────────────────────────────────────────
  scenarioSel.addEventListener('change', () => {
    state.scenario = scenarioSel.value;
    state.showTest = false;
    syncToggleUI();
    resetVariability();
    fetchAndRender();
  });

  let nDebounce = null;
  nSlider.addEventListener('input', () => {
    state.splitPct = +nSlider.value;
    nVal.textContent = state.splitPct;
    state.showTest = false;
    syncToggleUI();
    resetVariability();
    clearTimeout(nDebounce);
    nDebounce = setTimeout(fetchAndRender, 150);
  });

  degreeSlider.addEventListener('input', () => {
    state.degree = +degreeSlider.value;
    degreeVal.textContent = state.degree;
    if (state.data) {
      renderMainChart();
      updateMainRmse();
      updateRmseMarker();
    }
  });

  testToggle.addEventListener('click', () => {
    state.showTest = !state.showTest;
    syncToggleUI();
    if (state.data) renderAll();
  });

  // ── UI sync ───────────────────────────────────────────────────────────────
  function syncToggleUI() {
    testToggle.textContent = state.showTest ? 'Hide held-out data' : 'Show held-out data';
    testToggle.classList.toggle('active', state.showTest);
    placeholder.style.display = state.showTest ? 'none' : '';
    bestTitle.textContent = state.showTest && state.data
      ? `Best fit: degree ${state.data.best_degree}`
      : 'Best fit';
    if (state.showTest && !state.revealed) {
      state.revealed = true;
      revealSection.classList.remove('hidden');
    }
  }

  // ── Variability reset ─────────────────────────────────────────────────────
  function resetVariability() {
    state.showVariability = false;
    state.variabilityData = null;
    bvPanel.classList.add('hidden');
    bvBtn.classList.remove('hidden');
    ready.bv = false;
  }

  bvBtn.addEventListener('click', () => {
    if (state.showVariability) return;
    state.variabilityData = computeVariability(state.scenario, state.splitPct);
    state.showVariability = true;
    bvBtn.classList.add('hidden');
    bvPanel.classList.remove('hidden');
    // defer one frame so the browser lays out the newly-visible panel before Plotly measures it
    requestAnimationFrame(() => renderVariabilityChart());
  });

  // ── Scenarios + client-side data generation ───────────────────────────────
  // Config mirrors backend.demos.overfitting._SCENARIOS. true_fn is code, so it
  // lives here; the committed JSON holds only the fixed 100 points per scenario.
  const N_POINTS = 100, N_CURVE = 200, MAX_DEGREE = 20, VAR_MAX_DEGREE = 10, N_SPLITS = 100;
  const SCENARIOS = {
    cubic:    { seed: 40, x_range: [-2.5, 2.5], noise_std: 1.0, trueFn: x => 0.5 * x ** 3 - x + 0.3 },
    sine:     { seed: 7,  x_range: [-3.0, 3.0], noise_std: 0.5, trueFn: x => Math.sin(Math.PI * x / 2) },
    linear:   { seed: 13, x_range: [-2.5, 2.5], noise_std: 0.5, trueFn: x => 1.2 * x + 0.4 },
    surprise: { seed: 13, x_range: [-2.0, 2.0], noise_std: 0.1,
                x_inner_range: [-1.0, 1.0], x_low_fraction: 0.8,
                trueFn: x => (Math.abs(x) <= 1 ? x ** 3 - x ** 2 + 1 : 1.0) },
  };

  let COMMITTED = null;  // fixed generate points per scenario, fetched once

  function linspace(a, b, n) {
    const out = new Array(n);
    const step = n > 1 ? (b - a) / (n - 1) : 0;
    for (let i = 0; i < n; i++) out[i] = a + step * i;
    return out;
  }
  function rmse(actual, pred) {
    let s = 0;
    for (let i = 0; i < actual.length; i++) { const r = actual[i] - pred[i]; s += r * r; }
    return actual.length ? Math.sqrt(s / actual.length) : 0;
  }

  // Polynomial fits (degrees 0..MAX_DEGREE) on the committed points, split at
  // train_pct. Reproduces the old /generate response shape.
  function computeGenerate(scenario, splitPct) {
    const cfg = SCENARIOS[scenario];
    const { x: allX, y: allY } = COMMITTED[scenario];
    const nTrain = Math.round(N_POINTS * splitPct / 100);
    const train_x = allX.slice(0, nTrain), train_y = allY.slice(0, nTrain);
    const test_x = allX.slice(nTrain), test_y = allY.slice(nTrain);
    const curve_x = linspace(cfg.x_range[0], cfg.x_range[1], N_CURVE);
    const true_curve_y = curve_x.map(cfg.trueFn);

    const fits = [];
    let bestDeg = 0, bestTest = Infinity;
    for (let deg = 0; deg <= MAX_DEGREE; deg++) {
      const coeffs = polyfit(train_x, train_y, deg);
      const train_rmse = rmse(train_y, polyval(coeffs, train_x));
      const test_rmse = rmse(test_y, polyval(coeffs, test_x));
      fits.push({ degree: deg, train_rmse, test_rmse, curve_y: polyval(coeffs, curve_x) });
      if (test_rmse < bestTest) { bestTest = test_rmse; bestDeg = deg; }
    }
    return { train_x, train_y, test_x, test_y, curve_x, true_curve_y, fits, best_degree: bestDeg, x_range: cfg.x_range };
  }

  // Draw N_POINTS fresh (x, y) and split — JS port of the backend _sample_split.
  function sampleSplit(cfg, rng, trainPct) {
    let allX;
    if (cfg.x_low_fraction != null) {
      const [imin, imax] = cfg.x_inner_range;
      const nLow = Math.round(N_POINTS * cfg.x_low_fraction);
      const nHigh = N_POINTS - nLow;
      const xInner = Array.from({ length: nLow }, () => rng.uniform(imin, imax));
      rng.shuffle(xInner);
      const nLeft = Math.floor(nHigh / 2), nRight = nHigh - nLeft;
      const [xmin, xmax] = cfg.x_range;
      const xOuter = [
        ...Array.from({ length: nLeft }, () => rng.uniform(xmin, imin)),
        ...Array.from({ length: nRight }, () => rng.uniform(imax, xmax)),
      ];
      rng.shuffle(xOuter);
      allX = [...xInner, ...xOuter];
    } else {
      const [xmin, xmax] = cfg.x_range;
      allX = Array.from({ length: N_POINTS }, () => rng.uniform(xmin, xmax));
      rng.shuffle(allX);
    }
    const allY = allX.map(x => cfg.trueFn(x) + rng.normal(0, cfg.noise_std));
    const nTrain = Math.round(N_POINTS * trainPct);
    return {
      train_x: allX.slice(0, nTrain), train_y: allY.slice(0, nTrain),
      test_x: allX.slice(nTrain), test_y: allY.slice(nTrain),
    };
  }

  // Bias-variance spread: N_SPLITS fresh resamples, fit per degree 0..10.
  function computeVariability(scenario, splitPct) {
    const cfg = SCENARIOS[scenario];
    const results = [];
    for (let deg = 0; deg <= VAR_MAX_DEGREE; deg++) results.push({ degree: deg, train_rmses: [], test_rmses: [] });
    for (let i = 0; i < N_SPLITS; i++) {
      const rng = makeRng(cfg.seed * 100 + i);
      const { train_x, train_y, test_x, test_y } = sampleSplit(cfg, rng, splitPct / 100);
      for (let deg = 0; deg <= VAR_MAX_DEGREE; deg++) {
        const coeffs = polyfit(train_x, train_y, deg);
        results[deg].train_rmses.push(rmse(train_y, polyval(coeffs, train_x)));
        results[deg].test_rmses.push(rmse(test_y, polyval(coeffs, test_x)));
      }
    }
    return { results, n_splits: N_SPLITS };
  }

  // ── Data ──────────────────────────────────────────────────────────────────
  async function fetchAndRender() {
    if (!COMMITTED) COMMITTED = await getJSON('data/under_overfitting.json');
    state.data = computeGenerate(state.scenario, state.splitPct);
    syncToggleUI();
    renderAll();
  }

  // ── Y-axis range (fixed per dataset so charts don't jump while sliding) ───
  function yRange() {
    const d = state.data;
    const all = [...d.train_y, ...d.test_y, ...d.true_curve_y];
    const mn = Math.min(...all);
    const mx = Math.max(...all);
    const pad = (mx - mn) * 0.18;
    return [mn - pad, mx + pad];
  }

  // ── Shared trace builders ─────────────────────────────────────────────────
  function scatterTraces(d, deg, small) {
    const fit = d.fits[deg];
    const sz = small ? 5 : 7;
    return [
      {
        x: d.train_x, y: d.train_y, mode: 'markers', name: 'Train',
        marker: { color: C.train, size: sz }, type: 'scatter',
        showlegend: !small,
      },
      {
        x: d.test_x, y: d.test_y, mode: 'markers', name: 'Held-out',
        marker: { color: C.test, size: sz, symbol: 'diamond' }, type: 'scatter',
        visible: state.showTest,
        showlegend: !small,
      },
      {
        x: d.curve_x, y: d.true_curve_y, mode: 'lines', name: 'True function',
        line: { color: C.true_fn, width: small ? 1.5 : 2, dash: 'dot' }, type: 'scatter',
        showlegend: !small,
      },
      {
        x: d.curve_x, y: fit.curve_y, mode: 'lines', name: `Degree ${deg}`,
        line: { color: C.fit, width: small ? 2 : 2.5 }, type: 'scatter',
        showlegend: !small,
      },
    ];
  }

  // ── Main chart ────────────────────────────────────────────────────────────
  function mainLayout() {
    return {
      margin: { l: 48, r: 16, t: 12, b: 44 },
      height: 360,
      showlegend: true,
      legend: { orientation: 'h', x: 0.5, xanchor: 'center', y: 1.0, yanchor: 'bottom' },
      xaxis: { title: 'x', zeroline: false },
      yaxis: { title: 'y', zeroline: false, range: yRange() },
      paper_bgcolor: 'transparent',
      plot_bgcolor: '#fff',
    };
  }

  function renderMainChart() {
    const traces = scatterTraces(state.data, state.degree, false);
    if (!ready.main) {
      Plotly.newPlot('of-main-chart', traces, mainLayout(), PLOTLY_CFG);
      ready.main = true;
    } else {
      Plotly.react('of-main-chart', traces, mainLayout());
    }
  }

  function updateMainRmse() {
    const fit = state.data.fits[state.degree];
    let html = `Train RMSE: <strong>${fit.train_rmse.toFixed(3)}</strong>`;
    if (state.showTest) {
      html += `&ensp;&middot;&ensp;Held-out RMSE: <strong>${fit.test_rmse.toFixed(3)}</strong>`;
    }
    mainRmse.innerHTML = html;
  }

  // ── RMSE chart ────────────────────────────────────────────────────────────
  function rmseTraces() {
    const d = state.data;
    const degrees = d.fits.map(f => f.degree);
    const yMax = Math.max(...d.fits.map(f => f.test_rmse), ...d.fits.map(f => f.train_rmse)) * 1.15;
    return [
      {
        x: degrees, y: d.fits.map(f => f.train_rmse),
        mode: 'lines+markers', name: 'Train RMSE',
        line: { color: C.rmse_train, width: 2 },
        marker: { color: C.rmse_train, size: 6 }, type: 'scatter',
      },
      {
        x: degrees, y: d.fits.map(f => f.test_rmse),
        mode: 'lines+markers', name: 'Held-out RMSE',
        line: { color: C.rmse_test, width: 2 },
        marker: { color: C.rmse_test, size: 6 }, type: 'scatter',
        visible: state.showTest,
      },
      {
        x: [state.degree, state.degree], y: [0, yMax],
        mode: 'lines', name: 'Selected degree',
        line: { color: C.marker, width: 1.5, dash: 'dash' }, type: 'scatter',
        showlegend: false,
      },
    ];
  }

  function rmseLayout() {
    return {
      margin: { l: 56, r: 16, t: 16, b: 52 },
      height: 240,
      showlegend: true,
      legend: { x: 0.5, y: 1, xanchor: 'center', yanchor: 'top' },
      xaxis: { title: 'Polynomial degree', tickvals: [0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20] },
      yaxis: { title: 'RMSE', rangemode: 'tozero' },
      paper_bgcolor: '#fff',
      plot_bgcolor: '#fff',
    };
  }

  function renderRmseChart() {
    const traces = rmseTraces();
    if (!ready.rmse) {
      Plotly.newPlot('of-rmse-chart', traces, rmseLayout(), PLOTLY_CFG);
      ready.rmse = true;
    } else {
      Plotly.react('of-rmse-chart', traces, rmseLayout());
    }
  }

  function updateRmseMarker() {
    if (!ready.rmse) return;
    const d = state.data;
    const yMax = Math.max(...d.fits.map(f => f.test_rmse), ...d.fits.map(f => f.train_rmse)) * 1.15;
    Plotly.restyle('of-rmse-chart', { x: [[state.degree, state.degree]], y: [[0, yMax]] }, [2]);
  }

  // ── Comparison panels ─────────────────────────────────────────────────────
  const PANELS = [
    { divId: 'of-panel-underfit', rmseId: 'of-panel-underfit-rmse', readyKey: 'underfit', deg: () => 0 },
    { divId: 'of-panel-best',     rmseId: 'of-panel-best-rmse',     readyKey: 'best',     deg: () => state.data.best_degree },
    { divId: 'of-panel-overfit',  rmseId: 'of-panel-overfit-rmse',  readyKey: 'overfit',  deg: () => state.data.fits[state.data.fits.length - 1].degree },
  ];

  function panelLayout() {
    return {
      margin: { l: 36, r: 8, t: 8, b: 28 },
      height: 200,
      showlegend: false,
      xaxis: { zeroline: false, showticklabels: true },
      yaxis: { zeroline: false, range: yRange() },
      paper_bgcolor: '#fff',
      plot_bgcolor: '#fff',
    };
  }

  function renderPanels() {
    for (const p of PANELS) {
      const deg = p.deg();
      const traces = scatterTraces(state.data, deg, true);
      const layout = panelLayout();
      if (!ready[p.readyKey]) {
        Plotly.newPlot(p.divId, traces, layout, PLOTLY_CFG);
        ready[p.readyKey] = true;
      } else {
        Plotly.react(p.divId, traces, layout);
      }
      const fit = state.data.fits[deg];
      let html = `Train RMSE: <strong>${fit.train_rmse.toFixed(3)}</strong>`;
      if (state.showTest) {
        html += `&ensp;&middot;&ensp;Held-out RMSE: <strong>${fit.test_rmse.toFixed(3)}</strong>`;
      }
      document.getElementById(p.rmseId).innerHTML = html;
    }
    bestTitle.textContent = state.showTest
      ? `Best fit: degree ${state.data.best_degree}`
      : 'Best fit';
  }

  // ── Bias-variance chart ───────────────────────────────────────────────────
  function renderVariabilityChart() {
    const d = state.variabilityData;
    const results = d.results.filter(r => r.degree <= 10);
    const degrees = results.map(r => r.degree);
    const nSplits = d.n_splits;

    const meanTrain = results.map(r => r.train_rmses.reduce((a, b) => a + b, 0) / nSplits);
    const meanTest  = results.map(r => r.test_rmses.reduce((a, b) => a + b, 0) / nSplits);

    const allVals = results.flatMap(r => [...r.train_rmses, ...r.test_rmses]);
    const yMax = Math.max(...allVals) * 1.1;

    const alpha = Math.max(0.1, 1.5 / nSplits).toFixed(2);
    const cTrain = `rgba(70,130,180,${alpha})`;
    const cTest  = `rgba(224,123,57,${alpha})`;
    const traces = [];

    // Individual shaded lines — drawn first so bold means render on top
    for (let i = 0; i < nSplits; i++) {
      traces.push({
        x: degrees, y: results.map(r => r.train_rmses[i]),
        mode: 'lines', line: { color: cTrain, width: 1 },
        legendgroup: 'train', showlegend: false, type: 'scatter',
      });
    }
    for (let i = 0; i < nSplits; i++) {
      traces.push({
        x: degrees, y: results.map(r => r.test_rmses[i]),
        mode: 'lines', line: { color: cTest, width: 1 },
        legendgroup: 'heldout', showlegend: false, type: 'scatter',
      });
    }

    // Bold mean lines — drawn last so they sit on top; these carry the legend
    traces.push({
      x: degrees, y: meanTrain, mode: 'lines', name: 'Train RMSE (mean)',
      line: { color: C.rmse_train, width: 2.5 },
      legendgroup: 'train', showlegend: true, type: 'scatter',
    });
    traces.push({
      x: degrees, y: meanTest, mode: 'lines', name: 'Held-out RMSE (mean)',
      line: { color: C.rmse_test, width: 2.5 },
      legendgroup: 'heldout', showlegend: true, type: 'scatter',
    });

    // Vertical marker at best degree (from fixed split)
    traces.push({
      x: [state.data.best_degree, state.data.best_degree], y: [0, yMax],
      mode: 'lines', line: { color: C.marker, width: 1.5, dash: 'dash' },
      type: 'scatter', showlegend: false,
    });

    const layout = {
      margin: { l: 56, r: 16, t: 16, b: 52 },
      height: 240,
      showlegend: true,
      legend: { x: 0.5, y: 1, xanchor: 'center', yanchor: 'top' },
      xaxis: { title: 'Polynomial degree', tickvals: [0,1,2,3,4,5,6,7,8,9,10], range: [-0.3, 10.3] },
      yaxis: { title: 'RMSE', range: [0, 3] },
      paper_bgcolor: '#fff',
      plot_bgcolor: '#fff',
    };
    if (!ready.bv) {
      Plotly.newPlot('of-bv-chart', traces, layout, PLOTLY_CFG);
      ready.bv = true;
    } else {
      Plotly.react('of-bv-chart', traces, layout);
    }
  }

  // ── Full render ───────────────────────────────────────────────────────────
  function renderAll() {
    renderMainChart();
    updateMainRmse();
    renderPanels();
    renderRmseChart();
  }

  // ── Init (only when demo section is first shown) ──────────────────────────
  let bootstrapped = false;

  function bootstrap() {
    if (!bootstrapped) {
      bootstrapped = true;
      fetchAndRender();
    }
  }

  registerDemo('under_overfitting', { bootstrap });
})();
