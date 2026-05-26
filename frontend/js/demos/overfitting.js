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

  const PLOTLY_CFG = { responsive: true, displayModeBar: false };

  // ── State ─────────────────────────────────────────────────────────────────
  const state = {
    scenario: 'cubic',
    splitPct: 50,
    degree: 1,
    showTest: false,
    showVariability: false,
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
      ? `Best fit — degree ${state.data.best_degree}`
      : 'Best fit';
  }

  // ── Variability reset ─────────────────────────────────────────────────────
  function resetVariability() {
    state.showVariability = false;
    state.variabilityData = null;
    bvPanel.classList.add('hidden');
    ready.bv = false;
  }

  bvBtn.addEventListener('click', async () => {
    if (state.showVariability) return;
    const res = await fetch('/api/overfitting/variability', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ scenario: state.scenario, train_pct: state.splitPct / 100 }),
    });
    state.variabilityData = await res.json();
    state.showVariability = true;
    bvPanel.classList.remove('hidden');
    // defer one frame so the browser lays out the newly-visible panel before Plotly measures it
    requestAnimationFrame(() => renderVariabilityChart());
  });

  // ── Data ──────────────────────────────────────────────────────────────────
  async function fetchAndRender() {
    const res = await fetch('/api/overfitting/generate', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ scenario: state.scenario, train_pct: state.splitPct / 100 }),
    });
    state.data = await res.json();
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
      ? `Best fit — degree ${state.data.best_degree}`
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

  // Expose so main.js can call it on nav activation
  window._overfittingBootstrap = bootstrap;
})();
