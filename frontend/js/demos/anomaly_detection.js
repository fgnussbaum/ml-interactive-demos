(() => {
  const state = {
    loaded: false,
    scenario: 'unimodal',
    trainValues: [],
    trainStats: { mean: 0, std: 1 },
    ifTrainScores: [],
    ifThreshold: 0,
    ifPercentile: 95,
    testValues: [],
    testLabels: [],
    ifTestScores: [],
    zThreshold: 2.5,
    yRange: [-0.05, 1.05],
    testRevealed: false,
  };

  const TRAIN_COLOR = '#1f77b4';
  const FLAG_COLOR  = '#e45756';
  const TEST_COLOR  = '#ff7f0e';

  const RANGE = {
    z:  { min: 1.0, max: 4.0, step: 0.1, def: 2.5 },
    if: { min: 75,  max: 99,  step: 1,   def: 95  },
  };

  const SCENARIO_NOTES = {
    unimodal:    'Single-mode data: both detectors caught all 5 anomalies. ' +
                 'Z-score is well-suited when training data follows one distribution.',
    bimodal:     'Two-mode data: Isolation Forest caught all 5 anomalies. ' +
                 'Z-score missed the 2 dead-zone points (test indices 35–36, values ≈ 0.40) — ' +
                 'they are close to the overall mean yet sit in a sparse region ' +
                 'between the two modes where no training points exist.',
    drifting:    'Concept drift: the test distribution drifted from ≈ 0.30 to ≈ 0.52. ' +
                 'Both detectors, frozen at training time, treat the drifted-but-normal ' +
                 'points as anomalies — precision collapses while recall stays high. ' +
                 'The true spikes (≈ 0.93) are still caught, but buried in false alarms. ' +
                 'In production, models must be periodically retrained or paired with a drift detector.',
    contaminated:'Contaminated training: 10% of training labels were wrong. ' +
                 'This inflated the z-score mean and std, shifting the detection boundary ' +
                 'outward so moderate test anomalies (≈ 0.55) appear "normal" to z-score. ' +
                 'Isolation Forest, which measures structural isolation rather than distance ' +
                 'from the mean, is less sensitive to this kind of label noise.',
  };

  // ── layout helpers ────────────────────────────────────────────────────────

  function makeLayout(extra = {}) {
    return {
      height: 300,
      margin: { t: 20, b: 45, l: 55, r: 20 },
      xaxis: { title: 'Index', zeroline: false },
      yaxis: { title: 'Response time (norm.)', range: state.yRange },
      showlegend: false,
      ...extra,
    };
  }

  function thresholdShapes() {
    const { mean, std } = state.trainStats;
    const z = state.zThreshold;
    const upper = mean + z * std;
    const lower = mean - z * std;
    const n = state.trainValues.length;
    return [
      { type: 'line', x0: -0.5, x1: n - 0.5, y0: mean,  y1: mean,
        line: { color: '#999', dash: 'dot',  width: 1 }, layer: 'below' },
      { type: 'line', x0: -0.5, x1: n - 0.5, y0: upper, y1: upper,
        line: { color: FLAG_COLOR, dash: 'dash', width: 1.5 } },
      { type: 'line', x0: -0.5, x1: n - 0.5, y0: lower, y1: lower,
        line: { color: FLAG_COLOR, dash: 'dash', width: 1.5 } },
    ];
  }

  function thresholdAnnotations() {
    const { mean, std } = state.trainStats;
    const z = state.zThreshold;
    const upper = mean + z * std;
    const lower = mean - z * std;
    const n = state.trainValues.length;
    return [
      { x: n - 1, y: upper, xanchor: 'right', yanchor: 'bottom',
        text: `+${z.toFixed(1)}σ`, showarrow: false,
        font: { color: FLAG_COLOR, size: 10 } },
      { x: n - 1, y: lower, xanchor: 'right', yanchor: 'top',
        text: `−${z.toFixed(1)}σ`, showarrow: false,
        font: { color: FLAG_COLOR, size: 10 } },
    ];
  }

  // ── helpers ───────────────────────────────────────────────────────────────

  function trainIndices() {
    return Array.from({ length: state.trainValues.length }, (_, i) => i);
  }

  function zFlag(v) {
    const { mean, std } = state.trainStats;
    return Math.abs(v - mean) / std > state.zThreshold;
  }

  function computeIFThreshold() {
    const sorted = [...state.ifTrainScores].sort((a, b) => a - b);
    const idx = (state.ifPercentile / 100) * (sorted.length - 1);
    const lo = Math.floor(idx), hi = Math.ceil(idx);
    state.ifThreshold = lo === hi ? sorted[lo]
      : sorted[lo] + (idx - lo) * (sorted[hi] - sorted[lo]);
  }

  function rollingMean(arr, w) {
    const half = Math.floor(w / 2);
    return arr.map((_, i) => {
      const s = Math.max(0, i - half);
      const e = Math.min(arr.length, i + half + 1);
      const sl = arr.slice(s, e);
      return sl.reduce((a, b) => a + b, 0) / sl.length;
    });
  }

  /** Contiguous runs of label===1 → Plotly rect shapes (yref:'paper') */
  function anomalyShapes(labels, offset) {
    const shapes = [];
    let start = null;
    for (let i = 0; i <= labels.length; i++) {
      if (i < labels.length && labels[i] === 1) {
        if (start === null) start = i;
      } else if (start !== null) {
        shapes.push({
          type: 'rect',
          x0: offset + start - 0.5,
          x1: offset + i - 0.5,
          yref: 'paper', y0: 0, y1: 1,
          fillcolor: 'rgba(220,50,50,0.15)',
          line: { width: 0 },
          layer: 'below',
        });
        start = null;
      }
    }
    return shapes;
  }

  function computeMetrics(preds, labels) {
    let tp = 0, fp = 0, tn = 0, fn = 0;
    for (let i = 0; i < labels.length; i++) {
      if      (preds[i] === 1 && labels[i] === 1) tp++;
      else if (preds[i] === 1 && labels[i] === 0) fp++;
      else if (preds[i] === 0 && labels[i] === 1) fn++;
      else                                         tn++;
    }
    const n = labels.length;
    return {
      tp, fp, tn, fn,
      accuracy:  (tp + tn) / n,
      precision: tp + fp > 0 ? tp / (tp + fp) : 0,
      recall:    tp + fn > 0 ? tp / (tp + fn) : 0,
    };
  }

  function pct(v) { return (v * 100).toFixed(0) + '%'; }

  function bar(v, color) {
    return `<div class="ad-bar-track">` +
           `<div class="ad-bar" style="width:${pct(v)};background:${color}"></div>` +
           `</div>`;
  }

  function renderMetrics(divId, title, metrics) {
    document.getElementById(divId).innerHTML = `
      <h4>${title}</h4>
      <table class="ad-conf-table">
        <tr><th></th><th>Pred Normal</th><th>Pred Anomaly</th></tr>
        <tr><th>True Normal</th><td>${metrics.tn}</td><td>${metrics.fp}</td></tr>
        <tr><th>True Anomaly</th><td>${metrics.fn}</td><td>${metrics.tp}</td></tr>
      </table>
      <div class="ad-metric-row">
        <span class="ad-metric-label">Accuracy</span>
        ${bar(metrics.accuracy, '#4c78a8')} ${pct(metrics.accuracy)}
      </div>
      <div class="ad-metric-row">
        <span class="ad-metric-label">Precision</span>
        ${bar(metrics.precision, '#54a24b')} ${pct(metrics.precision)}
      </div>
      <div class="ad-metric-row">
        <span class="ad-metric-label">Recall</span>
        ${bar(metrics.recall, '#f58518')} ${pct(metrics.recall)}
      </div>`;
  }

  // ── threshold optimizer ───────────────────────────────────────────────────

  function renderThresholdOptimizer() {
    const { mean, std } = state.trainStats;

    // Z-score: sweep full slider range
    const zSteps = [];
    for (let z = RANGE.z.min; z <= RANGE.z.max + 0.001; z += RANGE.z.step)
      zSteps.push(parseFloat(z.toFixed(1)));

    const zPrec = [], zRec = [], zF1 = [];
    for (const z of zSteps) {
      const preds = state.testValues.map(v => Math.abs(v - mean) / std > z ? 1 : 0);
      const m = computeMetrics(preds, state.testLabels);
      const f1 = (m.precision + m.recall) > 0
        ? 2 * m.precision * m.recall / (m.precision + m.recall) : 0;
      zPrec.push(m.precision);
      zRec.push(m.recall);
      zF1.push(f1);
    }
    const bestZ = zSteps[zF1.indexOf(Math.max(...zF1))];

    // IF: sweep full slider range
    const ifSteps = Array.from(
      { length: RANGE.if.max - RANGE.if.min + 1 },
      (_, i) => RANGE.if.min + i
    );
    const sorted = [...state.ifTrainScores].sort((a, b) => a - b);
    const ifPrec = [], ifRec = [], ifF1 = [];
    for (const p of ifSteps) {
      const idx = (p / 100) * (sorted.length - 1);
      const lo = Math.floor(idx), hi = Math.ceil(idx);
      const thr = lo === hi ? sorted[lo]
        : sorted[lo] + (idx - lo) * (sorted[hi] - sorted[lo]);
      const preds = state.ifTestScores.map(s => s > thr ? 1 : 0);
      const m = computeMetrics(preds, state.testLabels);
      const f1 = (m.precision + m.recall) > 0
        ? 2 * m.precision * m.recall / (m.precision + m.recall) : 0;
      ifPrec.push(m.precision);
      ifRec.push(m.recall);
      ifF1.push(f1);
    }
    const bestIF = ifSteps[ifF1.indexOf(Math.max(...ifF1))];

    const cursorShape = (x) => ({
      type: 'line', x0: x, x1: x, y0: 0, y1: 1, yref: 'paper',
      line: { color: FLAG_COLOR, dash: 'dash', width: 1.5 },
    });
    const bestShape = (x) => ({
      type: 'line', x0: x, x1: x, y0: 0, y1: 1, yref: 'paper',
      line: { color: '#4c78a8', dash: 'dot', width: 1 },
    });

    const baseLayout = {
      height: 280,
      margin: { t: 30, b: 55, l: 45, r: 15 },
      yaxis: { title: 'Score', range: [-0.05, 1.05] },
      showlegend: true,
      legend: { orientation: 'h', y: -0.32, font: { size: 11 } },
    };
    const traces = (xArr, prec, rec, f1) => [
      { x: xArr, y: prec, name: 'Precision', type: 'scatter', mode: 'lines',
        line: { color: '#54a24b' } },
      { x: xArr, y: rec,  name: 'Recall',    type: 'scatter', mode: 'lines',
        line: { color: '#f58518' } },
      { x: xArr, y: f1,   name: 'F1',        type: 'scatter', mode: 'lines',
        line: { color: '#4c78a8', width: 2.5 } },
    ];

    Plotly.react('ad-opt-z', traces(zSteps, zPrec, zRec, zF1), {
      ...baseLayout,
      title: { text: 'Z-score', font: { size: 13 } },
      xaxis: { title: 'Z threshold (σ)', zeroline: false },
      shapes: [cursorShape(state.zThreshold), bestShape(bestZ)],
      annotations: [
        { x: state.zThreshold, y: 0.97, yref: 'paper', xanchor: 'left',
          text: 'current', showarrow: false, font: { color: FLAG_COLOR, size: 9 } },
        { x: bestZ, y: 0.87, yref: 'paper', xanchor: 'left',
          text: `best F1 (${bestZ.toFixed(1)}σ)`, showarrow: false,
          font: { color: '#4c78a8', size: 9 } },
      ],
    }, { responsive: true, displayModeBar: false });

    Plotly.react('ad-opt-if', traces(ifSteps, ifPrec, ifRec, ifF1), {
      ...baseLayout,
      title: { text: 'Isolation Forest', font: { size: 13 } },
      xaxis: { title: 'Percentile threshold', zeroline: false },
      shapes: [cursorShape(state.ifPercentile), bestShape(bestIF)],
      annotations: [
        { x: state.ifPercentile, y: 0.97, yref: 'paper', xanchor: 'left',
          text: 'current', showarrow: false, font: { color: FLAG_COLOR, size: 9 } },
        { x: bestIF, y: 0.87, yref: 'paper', xanchor: 'left',
          text: `best F1 (p${bestIF})`, showarrow: false,
          font: { color: '#4c78a8', size: 9 } },
      ],
    }, { responsive: true, displayModeBar: false });
  }

  // ── rendering ─────────────────────────────────────────────────────────────

  function renderBaseline() {
    const colors = state.trainValues.map(v => zFlag(v) ? FLAG_COLOR : TRAIN_COLOR);
    const nFlagged = colors.filter(c => c === FLAG_COLOR).length;
    const zPct = (nFlagged / state.trainValues.length * 100).toFixed(1);
    document.getElementById('ad-z-flagged').textContent =
      `${nFlagged} flagged on training set (${zPct}%)`;
    Plotly.react('ad-scatter-baseline', [{
      x: trainIndices(), y: state.trainValues,
      type: 'scatter', mode: 'markers',
      marker: { color: colors, size: 5, opacity: 0.75 },
    }], makeLayout({
      shapes: thresholdShapes(),
      annotations: thresholdAnnotations(),
    }), { responsive: true, displayModeBar: false });
    renderBaselineHistogram();
  }

  function renderBaselineHistogram() {
    const vals = state.trainValues;
    const { mean, std } = state.trainStats;
    const z = state.zThreshold;
    const upper = mean + z * std;
    const lower = mean - z * std;
    const vMin = Math.min(...vals);
    const vMax = Math.max(...vals);
    const pad = (vMax - vMin) * 0.04;
    Plotly.react('ad-hist-baseline', [{
      x: vals,
      type: 'histogram',
      nbinsx: 60,
      marker: { color: TRAIN_COLOR, opacity: 0.7 },
    }], {
      height: 300,
      margin: { t: 20, b: 45, l: 55, r: 20 },
      xaxis: { title: 'Response time (norm.)', zeroline: false,
               range: [vMin - pad, vMax + pad] },
      yaxis: { title: 'Count' },
      showlegend: false,
      shapes: [
        { type: 'line', x0: mean,  x1: mean,  y0: 0, y1: 1, yref: 'paper',
          line: { color: '#999', dash: 'dot', width: 1 }, layer: 'below' },
        { type: 'line', x0: upper, x1: upper, y0: 0, y1: 1, yref: 'paper',
          line: { color: FLAG_COLOR, dash: 'dash', width: 1.5 } },
        { type: 'line', x0: lower, x1: lower, y0: 0, y1: 1, yref: 'paper',
          line: { color: FLAG_COLOR, dash: 'dash', width: 1.5 } },
      ],
      annotations: [
        { x: upper, y: 0.97, yref: 'paper', xanchor: 'left',  yanchor: 'top',
          text: `+${z.toFixed(1)}σ`, showarrow: false,
          font: { color: FLAG_COLOR, size: 9 } },
        { x: lower, y: 0.97, yref: 'paper', xanchor: 'right', yanchor: 'top',
          text: `−${z.toFixed(1)}σ`, showarrow: false,
          font: { color: FLAG_COLOR, size: 9 } },
      ],
    }, { responsive: true, displayModeBar: false });
  }

  function renderIFScores() {
    const scores = state.ifTrainScores;
    const colors = scores.map(s => s > state.ifThreshold ? FLAG_COLOR : TRAIN_COLOR);
    const nFlagged = colors.filter(c => c === FLAG_COLOR).length;
    const ifPct = (nFlagged / state.trainValues.length * 100).toFixed(1);
    document.getElementById('ad-if-flagged').textContent =
      `${nFlagged} flagged on training set (${ifPct}%)`;
    Plotly.react('ad-scatter-if', [{
      x: trainIndices(), y: state.trainValues,
      type: 'scatter', mode: 'markers',
      marker: { color: colors, size: 5, opacity: 0.85 },
    }], makeLayout(), { responsive: true, displayModeBar: false });
  }

  function renderIFDistribution() {
    const scores = state.ifTrainScores;
    const sMin = Math.min(...scores);
    const sMax = Math.max(...scores);
    const pad  = (sMax - sMin) * 0.04;
    Plotly.react('ad-hist-if', [{
      x: scores,
      type: 'histogram',
      nbinsx: 60,
      marker: { color: TRAIN_COLOR, opacity: 0.7 },
    }], {
      height: 300,
      margin: { t: 20, b: 45, l: 55, r: 20 },
      xaxis: { title: 'IF anomaly score (training)', zeroline: false,
               range: [sMin - pad, sMax + pad] },
      yaxis: { title: 'Count' },
      showlegend: false,
      shapes: [{
        type: 'line',
        x0: state.ifThreshold, x1: state.ifThreshold,
        y0: 0, y1: 1, yref: 'paper',
        line: { color: FLAG_COLOR, dash: 'dash', width: 1.5 },
      }],
      annotations: [{
        x: state.ifThreshold, y: 0.97, yref: 'paper',
        xanchor: 'left', yanchor: 'top',
        text: `p${state.ifPercentile}`, showarrow: false,
        font: { color: FLAG_COLOR, size: 9 },
      }],
    }, { responsive: true, displayModeBar: false });
  }

  // Panel 4: single figure with 3 vertically stacked subplots sharing x-axis
  function renderEvalPanel() {
    const nTrain = state.trainValues.length;
    const nTest  = state.testValues.length;
    const xs     = Array.from({ length: nTrain + nTest }, (_, i) => i);
    const w = 7;

    const { mean, std } = state.trainStats;
    const zTrainScores = state.trainValues.map(v => Math.abs(v - mean) / std);
    const zTestScores  = state.testValues.map(v => Math.abs(v - mean) / std);
    const allZScores   = [...zTrainScores, ...zTestScores];
    const zSmooth      = rollingMean(allZScores, w);
    const zColors = [
      ...zTrainScores.map(() => TRAIN_COLOR),
      ...zTestScores.map(z => z > state.zThreshold ? FLAG_COLOR : TEST_COLOR),
    ];

    const allIFScores = [...state.ifTrainScores, ...state.ifTestScores];
    const ifSmooth    = rollingMean(allIFScores, w);
    const ifColors = [
      ...state.ifTrainScores.map(() => TRAIN_COLOR),
      ...state.ifTestScores.map(s => s > state.ifThreshold ? FLAG_COLOR : TEST_COLOR),
    ];

    const all = [...state.trainValues, ...state.testValues];
    const lo = Math.min(...all), hi = Math.max(...all);
    const pad = (hi - lo) * 0.1;

    const shapes = [
      ...anomalyShapes(state.testLabels, nTrain),
      { type: 'line', x0: nTrain - 0.5, x1: nTrain - 0.5,
        y0: 0, y1: 1, yref: 'paper', xref: 'x',
        line: { color: '#bbb', dash: 'dot', width: 1 } },
    ];

    const testXs = Array.from({ length: nTest }, (_, i) => nTrain + i);
    const n = xs.length - 1;

    const traces = [
      // main scatter
      { x: trainIndices(), y: state.trainValues,
        type: 'scatter', mode: 'markers', name: 'Training',
        marker: { color: TRAIN_COLOR, size: 5, opacity: 0.5 },
        yaxis: 'y', showlegend: true },
      { x: testXs, y: state.testValues,
        type: 'scatter', mode: 'markers', name: 'Test',
        marker: { color: TEST_COLOR, size: 7, opacity: 0.9 },
        yaxis: 'y', showlegend: true },
      // z-score row
      { x: xs, y: allZScores, type: 'bar',
        marker: { color: zColors, opacity: 0.4, line: { width: 0 } },
        yaxis: 'y2', showlegend: false },
      { x: xs, y: zSmooth, type: 'scatter', mode: 'lines',
        line: { color: '#444', width: 2 },
        yaxis: 'y2', showlegend: false },
      { x: [0, n], y: [state.zThreshold, state.zThreshold],
        type: 'scatter', mode: 'lines',
        line: { color: FLAG_COLOR, dash: 'dash', width: 1.5 },
        yaxis: 'y2', showlegend: false, hoverinfo: 'none' },
      // IF score row
      { x: xs, y: allIFScores, type: 'bar',
        marker: { color: ifColors, opacity: 0.4, line: { width: 0 } },
        yaxis: 'y3', showlegend: false },
      { x: xs, y: ifSmooth, type: 'scatter', mode: 'lines',
        line: { color: '#444', width: 2 },
        yaxis: 'y3', showlegend: false },
      { x: [0, n], y: [state.ifThreshold, state.ifThreshold],
        type: 'scatter', mode: 'lines',
        line: { color: FLAG_COLOR, dash: 'dash', width: 1.5 },
        yaxis: 'y3', showlegend: false, hoverinfo: 'none' },
    ];

    Plotly.react('ad-panel4-chart', traces, {
      height: 480,
      margin: { t: 20, b: 40, l: 55, r: 20 },
      // shared x-axis anchored to the bottom subplot
      xaxis: { title: 'Index', zeroline: false, anchor: 'y3' },
      // main scatter (top, ~60% of height)
      yaxis: {
        title: 'Response time (norm.)',
        domain: [0.40, 1.0],
        range: [lo - pad, hi + pad],
      },
      // z-score row (middle, ~18%)
      yaxis2: {
        title: '|z|',
        domain: [0.21, 0.37],
        rangemode: 'tozero',
        anchor: 'x',
      },
      // IF score row (bottom, ~18%)
      yaxis3: {
        title: 'IF score',
        domain: [0.0, 0.17],
        rangemode: 'tozero',
        anchor: 'x',
      },
      showlegend: true,
      legend: { x: 0.01, y: 0.99, bgcolor: 'rgba(255,255,255,0.7)', font: { size: 11 } },
      shapes,
      annotations: [
        { x: n, y: state.zThreshold, xref: 'x', yref: 'y2',
          xanchor: 'right', yanchor: 'bottom',
          text: `${state.zThreshold.toFixed(1)}σ`, showarrow: false,
          font: { color: FLAG_COLOR, size: 9 } },
        { x: n, y: state.ifThreshold, xref: 'x', yref: 'y3',
          xanchor: 'right', yanchor: 'bottom',
          text: `p${state.ifPercentile}`, showarrow: false,
          font: { color: FLAG_COLOR, size: 9 } },
      ],
    }, { responsive: true, displayModeBar: false });
  }

  function updateEvalMetrics() {
    const labels = state.testLabels;
    const zPreds  = state.testValues.map(v => zFlag(v) ? 1 : 0);
    const ifPreds = state.ifTestScores.map(s => s > state.ifThreshold ? 1 : 0);
    renderMetrics('ad-metrics-z', 'Z-score baseline', computeMetrics(zPreds, labels));
    renderMetrics('ad-metrics-if', 'Isolation Forest', computeMetrics(ifPreds, labels));
    renderEvalPanel();
  }

  // ── scenario loading ──────────────────────────────────────────────────────

  async function loadScenario(scenario) {
    state.scenario = scenario;
    state.testRevealed = false;
    state.zThreshold = RANGE.z.def;
    state.ifPercentile = RANGE.if.def;

    const data = await fetch('/api/anomaly_detection/init', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ scenario }),
    }).then(r => r.json());

    state.trainValues   = data.train_values;
    state.trainStats    = data.train_stats;
    state.ifTrainScores = data.if_train_scores;
    computeIFThreshold();
    state.testValues    = data.test_values;
    state.testLabels    = data.test_labels;
    state.ifTestScores  = data.if_test_scores;

    const lo = Math.min(...state.trainValues);
    const hi = Math.max(...state.trainValues);
    const pad = (hi - lo) * 0.12;
    state.yRange = [lo - pad, hi + pad + 0.05];

    // Reset sliders
    document.getElementById('ad-z-slider').value = RANGE.z.def;
    document.getElementById('ad-z-val').textContent = RANGE.z.def.toFixed(1);
    document.getElementById('ad-if-slider').value = RANGE.if.def;
    document.getElementById('ad-if-val').textContent = RANGE.if.def;

    document.getElementById('ad-nudge-bimodal')
      .classList.toggle('hidden', scenario !== 'bimodal');
    document.getElementById('ad-nudge-drifting')
      .classList.toggle('hidden', scenario !== 'drifting');
    document.getElementById('ad-nudge-contaminated')
      .classList.toggle('hidden', scenario !== 'contaminated');

    // Reset panel 3 + 4
    document.getElementById('ad-panel4-chart').classList.add('hidden');
    document.getElementById('ad-metrics').classList.add('hidden');
    document.getElementById('ad-eval-note').classList.add('hidden');
    document.getElementById('ad-btn-reveal').disabled = false;
    document.getElementById('ad-threshold-panel').classList.add('hidden');
    document.getElementById('ad-scenario-select').value = scenario;

    renderBaseline();
    renderIFScores();
    renderIFDistribution();
  }

  // ── init & events ─────────────────────────────────────────────────────────

  function init() {
    // Configure sliders from RANGE — single source of truth
    const zSlider = document.getElementById('ad-z-slider');
    zSlider.min = RANGE.z.min; zSlider.max = RANGE.z.max; zSlider.step = RANGE.z.step;

    const ifSlider = document.getElementById('ad-if-slider');
    ifSlider.min = RANGE.if.min; ifSlider.max = RANGE.if.max; ifSlider.step = RANGE.if.step;

    document.getElementById('ad-scenario-select').addEventListener('change', e => {
      loadScenario(e.target.value);
    });

    document.getElementById('ad-z-slider').addEventListener('input', e => {
      state.zThreshold = parseFloat(e.target.value);
      document.getElementById('ad-z-val').textContent = e.target.value;
      renderBaseline();
      if (state.testRevealed) { updateEvalMetrics(); renderThresholdOptimizer(); }
    });

    document.getElementById('ad-if-slider').addEventListener('input', e => {
      state.ifPercentile = parseInt(e.target.value, 10);
      document.getElementById('ad-if-val').textContent = e.target.value;
      computeIFThreshold();
      renderIFScores();
      renderIFDistribution();
      if (state.testRevealed) { updateEvalMetrics(); renderThresholdOptimizer(); }
    });

    document.getElementById('ad-btn-reveal').addEventListener('click', () => {
      state.testRevealed = true;
      document.getElementById('ad-btn-reveal').disabled = true;
      document.getElementById('ad-panel4-chart').classList.remove('hidden');
      document.getElementById('ad-metrics').classList.remove('hidden');
      const note = document.getElementById('ad-eval-note');
      note.textContent = SCENARIO_NOTES[state.scenario];
      note.classList.remove('hidden');
      document.getElementById('ad-threshold-panel').classList.remove('hidden');
      updateEvalMetrics();
      renderThresholdOptimizer();
    });

    loadScenario('unimodal');
    state.loaded = true;
  }

  window._anomalyDetectionBootstrap = () => {
    if (!state.loaded) init();
  };
})();
