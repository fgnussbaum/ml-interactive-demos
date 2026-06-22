(() => {
  // ── Constants ───────────────────────────────────────────────────────────────
  const C_POS    = '#ff7f0e';   // class 1 (square) — matplotlib orange
  const C_NEG    = '#1f77b4';   // class 0 (circle) — matplotlib blue
  const C_MISS   = '#d62728';   // misclassification cross — matplotlib red
  const C_POS_BG = 'rgba(255,127,14,0.12)';
  const C_NEG_BG = 'rgba(31,119,180,0.12)';
  const N_BINS   = 50;
  const THRESH_STEPS = 200;     // precomputed threshold resolution

  // ── State ───────────────────────────────────────────────────────────────────
  const state = {
    probs:     [],
    labels:    [],
    threshold: 0.5,
    bins:      [],   // [{prob, label, binIdx, stackPos}]
    curves:    null, // precomputed {thresholds, accuracy, precision, recall}
    chart:     null, // Plotly chart reference
    metricHover: null, // null | 'accuracy' | 'precision' | 'recall' — drives canvas hover overlays
  };

  // ── Canvas setup ────────────────────────────────────────────────────────────
  const canvas  = document.getElementById('cl-canvas');
  const ctx     = canvas.getContext('2d');

  function resizeCanvas() {
    canvas.width  = canvas.offsetWidth || 800;
    canvas.height = 140;
  }

  // ── Binning ─────────────────────────────────────────────────────────────────
  function buildBins(probs, labels) {
    const stackCount = new Array(N_BINS).fill(0);
    return probs.map((p, i) => {
      const binIdx   = Math.min(Math.floor(p * N_BINS), N_BINS - 1);
      const stackPos = stackCount[binIdx]++;
      return { prob: p, label: labels[i], binIdx, stackPos };
    });
  }

  // ── Metrics ─────────────────────────────────────────────────────────────────
  function computeMetrics(probs, labels, threshold) {
    let TP = 0, FP = 0, TN = 0, FN = 0;
    for (let i = 0; i < probs.length; i++) {
      const pred = probs[i] >= threshold ? 1 : 0;
      if (pred === 1 && labels[i] === 1) TP++;
      else if (pred === 1 && labels[i] === 0) FP++;
      else if (pred === 0 && labels[i] === 0) TN++;
      else FN++;
    }
    const total = probs.length;
    const acc   = total > 0 ? (TP + TN) / total : 0;
    const prec  = (TP + FP) > 0 ? TP / (TP + FP) : null;
    const rec   = (TP + FN) > 0 ? TP / (TP + FN) : 0;
    return { TP, FP, TN, FN, acc, prec, rec };
  }

  function precomputeCurves(probs, labels) {
    const thresholds = [], accuracy = [], precision = [], recall = [];
    for (let i = 0; i <= THRESH_STEPS; i++) {
      const τ = i / THRESH_STEPS;
      const m = computeMetrics(probs, labels, τ);
      thresholds.push(τ);
      accuracy.push(m.acc);
      precision.push(m.prec);
      recall.push(m.rec);
    }
    return { thresholds, accuracy, precision, recall };
  }

  // ── Drawing ──────────────────────────────────────────────────────────────────
  const DOT_R = 6;
  const PAD_L = 24;
  const PAD_R = 24;
  const PAD_TOP = 10;

  function probToX(p) {
    return PAD_L + p * (canvas.width - PAD_L - PAD_R);
  }

  function draw() {
    const W = canvas.width;
    const H = canvas.height;
    ctx.clearRect(0, 0, W, H);

    const tx = probToX(state.threshold);

    // Background regions — dimmed when the hovered metric's universe isn't a
    // threshold-side region (Recall/Accuracy), so they don't compete visually
    const bgAlpha = (state.metricHover === 'recall' || state.metricHover === 'accuracy') ? 0.35 : 1;
    ctx.globalAlpha = bgAlpha;
    ctx.fillStyle = C_NEG_BG;
    ctx.fillRect(PAD_L, 0, tx - PAD_L, H);
    ctx.fillStyle = C_POS_BG;
    ctx.fillRect(tx, 0, W - PAD_R - tx, H);
    ctx.globalAlpha = 1;

    // Hover overlay: predicted-positive universe P' (Precision)
    if (state.metricHover === 'precision') {
      ctx.fillStyle = 'rgba(255,127,14,0.22)';
      ctx.fillRect(tx, 0, W - PAD_R - tx, H - 20);
      ctx.strokeStyle = C_POS;
      ctx.lineWidth = 1.5;
      ctx.setLineDash([5, 3]);
      ctx.strokeRect(tx + 1, 1, W - PAD_R - tx - 2, H - 22);
      ctx.setLineDash([]);
    }

    // Hover overlay: everyone universe Total (Accuracy)
    if (state.metricHover === 'accuracy') {
      ctx.strokeStyle = '#555';
      ctx.lineWidth = 1.5;
      ctx.setLineDash([5, 3]);
      ctx.strokeRect(PAD_L + 1, 1, W - PAD_L - PAD_R - 2, H - 22);
      ctx.setLineDash([]);
    }

    // Axis line
    ctx.strokeStyle = '#ccc';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(PAD_L, H - 18);
    ctx.lineTo(W - PAD_R, H - 18);
    ctx.stroke();

    // Axis labels
    ctx.fillStyle = '#888';
    ctx.font = '11px system-ui';
    ctx.textAlign = 'center';
    for (let v = 0; v <= 10; v++) {
      const x = probToX(v / 10);
      ctx.fillText((v / 10).toFixed(1), x, H - 4);
      ctx.strokeStyle = '#eee';
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(x, H - 20);
      ctx.lineTo(x, H - 14);
      ctx.stroke();
    }

    // "← circle" and "square →" region labels
    ctx.font = '11px system-ui';
    ctx.fillStyle = C_NEG;
    ctx.textAlign = 'left';
    if (tx > PAD_L + 50) ctx.fillText('← predict ○', PAD_L + 4, 27);
    ctx.fillStyle = C_POS;
    ctx.textAlign = 'right';
    if (tx < W - PAD_R - 50) ctx.fillText('predict ■ →', W - PAD_R - 4, 27);

    // Dots
    const maxStack = Math.max(...state.bins.map(b => b.stackPos), 0);
    const dotArea  = H - 32;   // available height above axis
    const step     = Math.min(DOT_R * 2 + 2, dotArea / Math.max(maxStack + 1, 1));

    for (const { prob, label, binIdx, stackPos } of state.bins) {
      const x = probToX((binIdx + 0.5) / N_BINS);
      const y = H - 22 - stackPos * step - DOT_R;

      const predicted = prob >= state.threshold ? 1 : 0;
      const isMiss    = predicted !== label;
      const color     = label === 1 ? C_POS : C_NEG;
      const category  = predicted === 1
        ? (label === 1 ? 'TP' : 'FP')
        : (label === 1 ? 'FN' : 'TN');
      const { opacity, ring } = hoverOverlay(category);

      ctx.globalAlpha = opacity;

      if (label === 1) {
        // Square
        ctx.fillStyle   = color;
        ctx.strokeStyle = '#fff';
        ctx.lineWidth   = 1;
        ctx.beginPath();
        ctx.rect(x - DOT_R, y - DOT_R, DOT_R * 2, DOT_R * 2);
        ctx.fill();
        ctx.stroke();
      } else {
        // Circle
        ctx.fillStyle   = color;
        ctx.strokeStyle = '#fff';
        ctx.lineWidth   = 1;
        ctx.beginPath();
        ctx.arc(x, y, DOT_R, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();
      }

      if (isMiss) {
        drawCross(x, y, DOT_R - 1);
      }

      ctx.globalAlpha = 1;
      if (ring === 'hit')       drawRing(x, y, color, 'hit');
      else if (ring === 'miss') drawRing(x, y, C_MISS, 'miss');
    }

    // Threshold line
    ctx.strokeStyle = '#333';
    ctx.lineWidth   = 2;
    ctx.setLineDash([4, 3]);
    ctx.beginPath();
    ctx.moveTo(tx, 0);
    ctx.lineTo(tx, H - 20);
    ctx.stroke();
    ctx.setLineDash([]);

    // Threshold handle triangle
    ctx.fillStyle = '#333';
    ctx.beginPath();
    ctx.moveTo(tx - 7, H - 20);
    ctx.lineTo(tx + 7, H - 20);
    ctx.lineTo(tx, H - 10);
    ctx.closePath();
    ctx.fill();

    // Threshold label — top, right of line when space allows, else left
    ctx.fillStyle = '#333';
    ctx.font      = 'bold 12px system-ui';
    const TEXT_W  = 60;  // approx pixel width of "τ = 0.00"
    if (tx + 6 + TEXT_W <= W - PAD_R) {
      ctx.textAlign = 'left';
      ctx.fillText(`τ = ${state.threshold.toFixed(2)}`, tx + 6, 13);
    } else {
      ctx.textAlign = 'right';
      ctx.fillText(`τ = ${state.threshold.toFixed(2)}`, Math.max(PAD_L + TEXT_W, tx - 6), 13);
    }
  }

  function drawCross(x, y, r) {
    ctx.strokeStyle = C_MISS;
    ctx.lineWidth   = 2;
    ctx.beginPath();
    ctx.moveTo(x - r, y - r); ctx.lineTo(x + r, y + r);
    ctx.moveTo(x + r, y - r); ctx.lineTo(x - r, y + r);
    ctx.stroke();
  }

  // ── Metric-card hover overlays ────────────────────────────────────────────
  // Maps a point's confusion-matrix category to how it renders while a metric
  // card is hovered: members of that metric's denominator ("universe") get an
  // outcome ring — hit (counted toward the numerator) or miss (the rest of the
  // same universe); everything outside the universe fades, so the highlighted
  // group reads as "this is the question this metric is asking".
  function hoverOverlay(category) {
    const hover = state.metricHover;
    if (!hover) return { opacity: 1, ring: null };

    if (hover === 'precision') {              // universe = P' = TP + FP
      if (category === 'TP') return { opacity: 1, ring: 'hit' };
      if (category === 'FP') return { opacity: 1, ring: 'miss' };
      return { opacity: 0.15, ring: null };
    }
    if (hover === 'recall') {                  // universe = P = TP + FN
      if (category === 'TP') return { opacity: 1, ring: 'hit' };
      if (category === 'FN') return { opacity: 1, ring: 'miss' };
      return { opacity: 0.15, ring: null };
    }
    // accuracy: universe = everyone — correct calls hit, wrong calls miss
    return (category === 'TP' || category === 'TN')
      ? { opacity: 1, ring: 'hit' }
      : { opacity: 1, ring: 'miss' };
  }

  function drawRing(x, y, color, kind) {
    ctx.save();
    ctx.strokeStyle = color;
    ctx.lineWidth   = 2.2;
    if (kind === 'hit') {
      ctx.shadowColor = color;
      ctx.shadowBlur  = 6;
    } else {
      ctx.setLineDash([3, 2]);
    }
    ctx.beginPath();
    ctx.arc(x, y, DOT_R + 4, 0, Math.PI * 2);
    ctx.stroke();
    ctx.restore();
  }

  // ── Metrics chart (Plotly) ────────────────────────────────────────────────
  function initChart() {
    const { thresholds, accuracy, precision, recall } = state.curves;
    const τ = state.threshold;

    const traces = [
      { x: thresholds, y: accuracy,  name: 'Accuracy',  line: { color: '#111',    width: 2 } },
      { x: thresholds, y: precision, name: 'Precision', line: { color: C_POS,     width: 2 } },
      { x: thresholds, y: recall,    name: 'Recall',    line: { color: C_NEG,     width: 2 } },
    ];

    const layout = {
      height: 220,
      margin: { t: 36, r: 20, b: 40, l: 44 },
      xaxis: { title: 'Threshold', range: [0, 1], tickformat: '.1f' },
      yaxis: { range: [0, 1.05], tickformat: '.2f' },
      legend: { orientation: 'h', x: 0.5, xanchor: 'center', y: 1.18, yanchor: 'bottom' },
      shapes: [thresholdShape(τ)],
      paper_bgcolor: 'rgba(0,0,0,0)',
      plot_bgcolor:  '#fafafa',
    };

    Plotly.newPlot('cl-metrics-chart', traces, layout, PLOTLY_CFG);
    initPRChart();
    state.chart = true;
  }

  function thresholdShape(τ) {
    return {
      type: 'line', x0: τ, x1: τ, y0: 0, y1: 1,
      xref: 'x', yref: 'paper',
      line: { color: '#333', width: 2, dash: 'dot' },
    };
  }

  function updateChartThreshold(τ) {
    Plotly.relayout('cl-metrics-chart', { shapes: [thresholdShape(τ)] });
    updatePRChart(τ);
  }

  // ── Precision-Recall chart (Plotly) ───────────────────────────────────────
  function prCurveTrace() {
    const { precision, recall } = state.curves;
    const pts = recall.map((r, i) => ({ r, p: precision[i] })).filter(pt => pt.p !== null);
    return {
      x: pts.map(pt => pt.r),
      y: pts.map(pt => pt.p),
      mode: 'lines',
      line: { color: '#555', width: 2 },
      showlegend: false,
    };
  }

  function prMarkerPoint(τ) {
    const { precision, recall } = state.curves;
    const idx = Math.min(Math.round(τ * THRESH_STEPS), THRESH_STEPS);
    const p = precision[idx];
    return p !== null ? { r: recall[idx], p } : null;
  }

  function prMarkerTrace(τ) {
    const pt = prMarkerPoint(τ);
    return {
      x: pt ? [pt.r] : [],
      y: pt ? [pt.p] : [],
      mode: 'markers',
      marker: { color: C_POS, size: 10, line: { color: '#fff', width: 2 } },
      showlegend: false,
    };
  }

  const PR_LAYOUT = {
    height: 220,
    margin: { t: 36, r: 20, b: 40, l: 44 },
    xaxis: { title: 'Recall',    range: [0, 1], tickformat: '.1f' },
    yaxis: { title: 'Precision', range: [0, 1.05], tickformat: '.2f' },
    paper_bgcolor: 'rgba(0,0,0,0)',
    plot_bgcolor:  '#fafafa',
  };

  function initPRChart() {
    Plotly.newPlot('cl-pr-chart', [prCurveTrace(), prMarkerTrace(state.threshold)], PR_LAYOUT, PLOTLY_CFG);
  }

  function updatePRChart(τ) {
    const pt = prMarkerPoint(τ);
    Plotly.restyle('cl-pr-chart', { x: [pt ? [pt.r] : []], y: [pt ? [pt.p] : []] }, [1]);
  }

  // ── DOM update ────────────────────────────────────────────────────────────
  function updateDOM(metrics) {
    const { TP, FP, TN, FN, acc, prec, rec } = metrics;
    const P    = TP + FN;
    const N    = TN + FP;
    const Pp   = TP + FP;
    const Np   = TN + FN;
    const total = TP + FP + TN + FN;

    const map = { TP, FP, TN, FN, P, N, PP: Pp, NP: Np, TOTAL: total };

    // Update all [data-metric] elements (confusion matrix cells + formula vars)
    document.querySelectorAll('[data-metric]').forEach(el => {
      const key = el.dataset.metric;
      const val = map[key];
      if (val === undefined) return;
      const countEl = el.querySelector('.count') || el.querySelector('.cl-cell-count');
      if (countEl) countEl.textContent = val;
    });

    // Scalar metric values
    document.getElementById('cl-acc-val').textContent  = acc  > 0 || TP + TN > 0 ? acc.toFixed(2)  : '—';
    const hasData = acc > 0 || TP + TN > 0;
    const barFill  = document.getElementById('cl-acc-bar-fill');
    const barLabel = document.getElementById('cl-acc-bar-label');
    if (barFill)  barFill.style.height    = (hasData ? acc * 100 : 0).toFixed(1) + '%';
    if (barLabel) barLabel.textContent    = hasData ? (acc * 100).toFixed(1) + '%' : '—';
    document.getElementById('cl-prec-val').textContent = (TP + FP) > 0 ? prec.toFixed(2) : '—';
    document.getElementById('cl-rec-val').textContent  = (TP + FN) > 0 ? rec.toFixed(2)  : '—';

    // Flowchart SVG counts
    setText('fl-total',  total);
    setText('fl-p',      P);
    setText('fl-n',      N);
    setText('fl-tp',     TP);
    setText('fl-fn',     FN);
    setText('fl-fp',     FP);
    setText('fl-tn',     TN);
    setText('fl-pp',     Pp);
    setText('fl-np',     Np);
    setText('fl-total2', total);
  }

  function setText(id, val) {
    const el = document.getElementById(id);
    if (el) el.textContent = val;
  }

  // ── Threshold interaction ────────────────────────────────────────────────
  let dragging = false;

  function thresholdFromEvent(e) {
    const rect = canvas.getBoundingClientRect();
    const clientX = e.touches ? e.touches[0].clientX : e.clientX;
    const x = clientX - rect.left;
    const τ = (x - PAD_L) / (canvas.width - PAD_L - PAD_R);
    return Math.max(0, Math.min(1, τ));
  }

  canvas.addEventListener('mousedown', e => { dragging = true; onMove(e); });
  canvas.addEventListener('mousemove', e => { if (dragging) onMove(e); });
  window.addEventListener('mouseup',   () => { dragging = false; });
  canvas.addEventListener('touchstart', e => { dragging = true; onMove(e); e.preventDefault(); }, { passive: false });
  canvas.addEventListener('touchmove',  e => { if (dragging) { onMove(e); e.preventDefault(); } }, { passive: false });
  window.addEventListener('touchend',   () => { dragging = false; });

  function onMove(e) {
    state.threshold = thresholdFromEvent(e);
    const m = computeMetrics(state.probs, state.labels, state.threshold);
    draw();
    updateDOM(m);
    if (state.chart) updateChartThreshold(state.threshold);
  }

  // ── Tooltip ──────────────────────────────────────────────────────────────
  const tooltip = (() => {
    const el = document.createElement('div');
    el.id = 'cl-tooltip';
    el.style.cssText = 'position:fixed;background:#333;color:#fff;padding:4px 8px;border-radius:4px;font-size:12px;pointer-events:none;display:none;z-index:1000;max-width:220px;line-height:1.4';
    document.body.appendChild(el);
    return el;
  })();

  function attachTooltips(root) {
    root.addEventListener('mouseover', e => {
      const target = e.target.closest('[data-tooltip]');
      if (!target) return;
      tooltip.textContent = target.dataset.tooltip;
      tooltip.style.display = 'block';
    });
    root.addEventListener('mousemove', e => {
      tooltip.style.left = (e.clientX + 12) + 'px';
      tooltip.style.top  = (e.clientY - 28) + 'px';
    });
    root.addEventListener('mouseout', e => {
      if (!e.target.closest('[data-tooltip]')) return;
      tooltip.style.display = 'none';
    });
  }

  // ── Dataset loading ──────────────────────────────────────────────────────
  let _allData = null;  // committed datasets, fetched once then cached
  async function loadDataset(name) {
    if (!_allData) _allData = await getJSON('data/classification_metrics.json');
    const data = _allData[name];
    state.probs  = data.probs;
    state.labels = data.labels;
    state.bins   = buildBins(state.probs, state.labels);
    state.curves = precomputeCurves(state.probs, state.labels);
    state.threshold = 0.5;

    const m = computeMetrics(state.probs, state.labels, state.threshold);
    draw();
    updateDOM(m);

    if (!state.chart) {
      initChart();
    } else {
      const { thresholds, accuracy, precision, recall } = state.curves;
      Plotly.react('cl-metrics-chart',
        [
          { x: thresholds, y: accuracy,  name: 'Accuracy',  line: { color: '#111',    width: 2 } },
          { x: thresholds, y: precision, name: 'Precision', line: { color: C_POS,     width: 2 } },
          { x: thresholds, y: recall,    name: 'Recall',    line: { color: C_NEG,     width: 2 } },
        ],
        {
          height: 220,
          margin: { t: 36, r: 20, b: 40, l: 44 },
          xaxis: { title: 'Threshold', range: [0, 1], tickformat: '.1f' },
          yaxis: { range: [0, 1.05], tickformat: '.2f' },
          legend: { orientation: 'h', x: 0.5, xanchor: 'center', y: 1.18, yanchor: 'bottom' },
          shapes: [thresholdShape(state.threshold)],
          paper_bgcolor: 'rgba(0,0,0,0)',
          plot_bgcolor:  '#fafafa',
        }
      );
      Plotly.react('cl-pr-chart', [prCurveTrace(), prMarkerTrace(state.threshold)], PR_LAYOUT);
    }
    updateChartThreshold(state.threshold);
  }

  // ── Bootstrap ────────────────────────────────────────────────────────────
  let _booted = false;

  function bootstrap() {
    resizeCanvas();
    if (!_booted) {
      _booted = true;
      const section = document.getElementById('demo-classification_metrics');
      attachTooltips(section);
      document.getElementById('cl-dataset').addEventListener('change', e => {
        loadDataset(e.target.value);
      });
      document.getElementById('cl-reveal-btn').addEventListener('click', () => {
        document.getElementById('cl-advanced').classList.remove('hidden');
        document.getElementById('cl-reveal-btn').classList.add('hidden');
        if (state.chart) requestAnimationFrame(() => window.dispatchEvent(new Event('resize')));
      });
      document.querySelectorAll('.cl-formula-card[data-metric-card]').forEach(card => {
        card.addEventListener('mouseenter', () => {
          state.metricHover = card.dataset.metricCard;
          draw();
        });
        card.addEventListener('mouseleave', () => {
          state.metricHover = null;
          draw();
        });
      });
      loadDataset('unseparated');
    } else {
      draw();
    }
  }

  window.addEventListener('resize', () => {
    if (!document.getElementById('demo-classification_metrics').classList.contains('active')) return;
    resizeCanvas();
    draw();
  });

  registerDemo('classification_metrics', { bootstrap });
})();
