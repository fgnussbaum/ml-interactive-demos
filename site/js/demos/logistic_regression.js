(() => {
  'use strict';

  // ── Constants ───────────────────────────────────────────────────────────────
  const C_POS  = '#ff7f0e';   // class 1 (square) — matplotlib orange
  const C_NEG  = '#1f77b4';   // class 0 (circle) — matplotlib blue
  const C_MISS = '#d62728';   // misclassification cross — matplotlib red
  const DATA_RANGE = 6;       // data occupies [-6, 6]^2 (matches the NN demo)
  const FIELD_RES  = 72;      // background heatmap grid resolution
  const FIELD_ALPHA = 140;    // 0..255 — translucent field so points stay legible
  const CE_YMAX = 5.0;        // clip loss curves before they blow up to infinity
  const BETA_MAX = 80;        // sharpness at the Step end of the slider (≈ a hard step)
  const LN_BMAX = Math.log(BETA_MAX);

  // ── State ───────────────────────────────────────────────────────────────────
  const state = {
    dataset: 'blobs',
    X: [], y: [],
    w: [0, 0], b: 0,
    beta: 1,              // Panel 1 output sharpness: f(z) = sigmoid(beta * z)
    selIdx: null,         // point currently shown (hovered preview, or the locked one)
    lockedIdx: null,      // point locked in by a click; hover reverts here on leave
    ceLabel: 1,           // 0 | 1 — true label shown in the CE explorer
    pHat: 0.7,
    ceReady: false,
  };

  // ── Math ──────────────────────────────────────────────────────────────────
  function sigmoid(z) {
    return z >= 0 ? 1 / (1 + Math.exp(-z)) : Math.exp(z) / (1 + Math.exp(z));
  }

  function scoreOf(pt) {
    return state.w[0] * pt[0] + state.w[1] * pt[1] + state.b;
  }

  // Fit (w, b) by batch gradient descent on cross-entropy. Features are
  // standardized internally for stable steps, then weights are mapped back to
  // raw coordinates so z = w·x + b uses the original x1, x2. Mirrors the
  // offline prototype offline/explore/logistic_regression.py.
  function fitLogistic(X, y, lr = 0.5, iters = 800) {
    const n = X.length;
    const mean = [0, 0], sd = [0, 0];
    for (const p of X) { mean[0] += p[0]; mean[1] += p[1]; }
    mean[0] /= n; mean[1] /= n;
    for (const p of X) { sd[0] += (p[0] - mean[0]) ** 2; sd[1] += (p[1] - mean[1]) ** 2; }
    sd[0] = Math.sqrt(sd[0] / n) || 1; sd[1] = Math.sqrt(sd[1] / n) || 1;

    const Xs = X.map(p => [(p[0] - mean[0]) / sd[0], (p[1] - mean[1]) / sd[1]]);
    let w0 = 0, w1 = 0, b = 0;
    for (let it = 0; it < iters; it++) {
      let g0 = 0, g1 = 0, gb = 0;
      for (let i = 0; i < n; i++) {
        const d = sigmoid(w0 * Xs[i][0] + w1 * Xs[i][1] + b) - y[i];
        g0 += d * Xs[i][0]; g1 += d * Xs[i][1]; gb += d;
      }
      w0 -= lr * g0 / n; w1 -= lr * g1 / n; b -= lr * gb / n;
    }
    const W0 = w0 / sd[0], W1 = w1 / sd[1];
    const B = b - w0 * mean[0] / sd[0] - w1 * mean[1] / sd[1];
    return { w: [W0, W1], b: B };
  }

  function accuracy() {
    let ok = 0;
    for (let i = 0; i < state.X.length; i++) {
      if ((scoreOf(state.X[i]) >= 0 ? 1 : 0) === state.y[i]) ok++;
    }
    return state.X.length ? ok / state.X.length : 0;
  }

  // ── Colour mapping: blue (0) → white (0.5) → orange (1) ────────────────────
  function valToRGB(t) {
    t = Math.max(0, Math.min(1, t));
    // endpoints match C_NEG (#1f77b4) and C_POS (#ff7f0e), white in the middle
    if (t < 0.5) {
      const s = t * 2;
      return [
        Math.round(31 + s * (244 - 31)),
        Math.round(119 + s * (244 - 119)),
        Math.round(180 + s * (244 - 180)),
      ];
    }
    const s = (t - 0.5) * 2;
    return [
      Math.round(244 + s * (255 - 244)),
      Math.round(244 + s * (127 - 244)),
      Math.round(244 + s * (14 - 244)),
    ];
  }

  // ── Pixel <-> data mapping (canvases are square, same size) ────────────────
  const toX = (v, W) => ((v + DATA_RANGE) / (2 * DATA_RANGE)) * W;
  const toY = (v, H) => H - ((v + DATA_RANGE) / (2 * DATA_RANGE)) * H;

  // ── Field rendering ─────────────────────────────────────────────────────────
  // The field colours each pixel by the squashed score sigmoid(beta * z). beta is
  // the Panel 1 sharpness slider (beta = 1 is the trained sigmoid, large beta a hard
  // step); Panel 2 always uses beta = 1. White (≈0.5) marks the uncertain band.
  function renderField(canvas, { beta = 1, selectable }) {
    const ctx = canvas.getContext('2d');
    const W = canvas.width, H = canvas.height;
    const res = FIELD_RES;

    const img = ctx.createImageData(res, res);
    for (let r = 0; r < res; r++) {
      const yv = DATA_RANGE - (r / (res - 1)) * 2 * DATA_RANGE;
      for (let c = 0; c < res; c++) {
        const xv = -DATA_RANGE + (c / (res - 1)) * 2 * DATA_RANGE;
        const t = sigmoid(beta * (state.w[0] * xv + state.w[1] * yv + state.b));
        const [rr, gg, bb] = valToRGB(t);
        const i = (r * res + c) * 4;
        img.data[i] = rr; img.data[i + 1] = gg; img.data[i + 2] = bb;
        img.data[i + 3] = FIELD_ALPHA;
      }
    }
    const tmp = document.createElement('canvas');
    tmp.width = tmp.height = res;
    tmp.getContext('2d').putImageData(img, 0, 0);

    ctx.clearRect(0, 0, W, H);
    ctx.imageSmoothingEnabled = true;
    ctx.drawImage(tmp, 0, 0, res, res, 0, 0, W, H);

    // z is linear, so the boundary level set sigmoid(beta*z)=0.5 ⟺ z=0 is a line,
    // and it does not move with beta.
    drawScoreLine(ctx, 0, false, W, H);
    drawPoints(ctx, W, H, selectable);
  }

  function drawScoreLine(ctx, c, dash, W, H) {
    const [w0, w1] = state.w, b = state.b;
    const norm2 = w0 * w0 + w1 * w1;
    if (norm2 < 1e-9) return;
    const px = (c - b) / norm2 * w0, py = (c - b) / norm2 * w1;  // closest pt to origin
    const norm = Math.sqrt(norm2);
    const dx = -w1 / norm, dy = w0 / norm;                       // unit vector along the line
    const T = DATA_RANGE * 3;                                     // data units to extend each way
    ctx.save();
    ctx.strokeStyle = '#222';
    ctx.lineWidth = 1.6;
    if (dash) ctx.setLineDash([6, 4]);
    ctx.beginPath();
    ctx.moveTo(toX(px - dx * T, W), toY(py - dy * T, H));
    ctx.lineTo(toX(px + dx * T, W), toY(py + dy * T, H));
    ctx.stroke();
    ctx.restore();
  }

  function drawPoints(ctx, W, H, selectable) {
    for (let i = 0; i < state.X.length; i++) {
      const [vx, vy] = state.X[i];
      const x = toX(vx, W), y = toY(vy, H);
      const cls = state.y[i];
      const color = cls === 1 ? C_POS : C_NEG;
      const miss = (scoreOf(state.X[i]) >= 0 ? 1 : 0) !== cls;

      ctx.lineWidth = 1;
      ctx.strokeStyle = '#fff';
      ctx.fillStyle = color;
      ctx.beginPath();
      if (cls === 1) ctx.rect(x - 4, y - 4, 8, 8);
      else           ctx.arc(x, y, 4.2, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();

      if (miss) {
        ctx.strokeStyle = C_MISS;
        ctx.lineWidth = 1.6;
        ctx.beginPath();
        ctx.moveTo(x - 3, y - 3); ctx.lineTo(x + 3, y + 3);
        ctx.moveTo(x + 3, y - 3); ctx.lineTo(x - 3, y + 3);
        ctx.stroke();
      }
    }

    if (!selectable) return;
    const ring = (idx, color, lw, dash) => {
      if (idx == null) return;
      const [vx, vy] = state.X[idx];
      ctx.save();
      ctx.strokeStyle = color;
      ctx.lineWidth = lw;
      if (dash) ctx.setLineDash([4, 3]);
      ctx.beginPath();
      ctx.arc(toX(vx, W), toY(vy, H), 9, 0, Math.PI * 2);
      ctx.stroke();
      ctx.restore();
    };
    // Locked point keeps a faint grey ring while a different point is previewed.
    if (state.lockedIdx !== state.selIdx) ring(state.lockedIdx, '#888', 1.4, false);
    ring(state.selIdx, '#111', 2.4, false);
  }

  function renderHook() {
    const canvas = document.getElementById('lr-hook-canvas');
    if (canvas) renderField(canvas, { beta: state.beta, selectable: false });
  }

  function renderSigmoid() {
    const canvas = document.getElementById('lr-sig-canvas');
    if (canvas) renderField(canvas, { beta: 1, selectable: true });
  }

  // ── Panel 1 morph curve: f(z) = sigmoid(beta*z) over a fixed z-range, plus the
  // relative slope 4·σ(1-σ) (peaks at 1 for every beta) so the gradient collapsing
  // to a spike as beta→step is visible. ─────────────────────────────────────────
  let _curveReady = false;
  function curveTraces() {
    const b = state.beta, N = 240, zs = [], f = [], slope = [];
    for (let i = 0; i <= N; i++) {
      const z = -6 + (12 * i) / N;
      const s = sigmoid(b * z);
      zs.push(z); f.push(s); slope.push(4 * s * (1 - s));
    }
    return [
      { x: zs, y: slope, mode: 'lines', name: 'slope',
        line: { color: '#bbb', width: 1.5, dash: 'dot' }, hoverinfo: 'skip' },
      { x: zs, y: f, mode: 'lines', name: 'model output',
        line: { color: C_NEG, width: 3 }, hoverinfo: 'skip' },
      { x: [0], y: [0.5], mode: 'markers', showlegend: false,
        marker: { color: '#222', size: 9, line: { color: '#fff', width: 2 } }, hoverinfo: 'skip' },
    ];
  }

  function curveLayout() {
    return {
      height: 320,
      margin: { t: 28, r: 16, b: 44, l: 48 },
      xaxis: { title: 'linear score  z = w·x + b', range: [-6, 6], zeroline: false },
      yaxis: { title: 'output', range: [-0.04, 1.06], tickvals: [0, 0.5, 1] },
      legend: { orientation: 'h', x: 0.5, xanchor: 'center', y: 1.16, yanchor: 'bottom' },
      paper_bgcolor: 'rgba(0,0,0,0)',
      plot_bgcolor: '#fafafa',
      shapes: [
        { type: 'line', x0: 0, x1: 0, y0: -0.04, y1: 1.06, line: { color: '#222', width: 1.4 } },
        { type: 'line', x0: -6, x1: 6, y0: 0.5, y1: 0.5, line: { color: '#bbb', width: 1, dash: 'dash' } },
      ],
    };
  }

  function renderCurve() {
    const el = document.getElementById('lr-curve-chart');
    if (!el) return;
    if (!_curveReady) {
      Plotly.newPlot(el, curveTraces(), curveLayout(), PLOTLY_CFG);
      _curveReady = true;
    } else {
      Plotly.react(el, curveTraces(), curveLayout());
    }
  }

  // ── Neuron diagram ──────────────────────────────────────────────────────────
  function setText(id, txt) {
    const el = document.getElementById(id);
    if (el) el.textContent = txt;
  }

  // Predicted-class glyph drawn after the p̂ output: orange square for class 1,
  // blue circle for class 0, matching the scatter markers (1 = square, 0 = circle).
  function setPredMark(cls) {
    const g = document.getElementById('lr-pred-mark');
    if (!g) return;
    g.innerHTML = cls == null
      ? ''
      : cls === 1
        ? '<rect x="397" y="136" width="16" height="16" fill="#ff7f0e" stroke="#fff" stroke-width="1.5"/>'
        : '<circle cx="405" cy="144" r="8.2" fill="#1f77b4" stroke="#fff" stroke-width="1.5"/>';
  }

  function drawSigIcon() {
    // small S-curve inside the sigmoid node (centre 300,100 r 28)
    const cx = 300, cy = 100, r = 20;
    const pts = [];
    for (let i = 0; i <= 24; i++) {
      const zz = -5 + (i / 24) * 10;
      const sx = cx + (zz / 5) * r * 0.85;
      const sy = cy - (sigmoid(zz) - 0.5) * r * 1.7;
      pts.push(`${sx.toFixed(1)},${sy.toFixed(1)}`);
    }
    const icon = document.getElementById('lr-sig-icon');
    if (icon) icon.setAttribute('d', 'M' + pts.join(' L'));
  }

  function updateNeuron() {
    setText('lr-nv-w1', state.w[0].toFixed(2));
    setText('lr-nv-w2', state.w[1].toFixed(2));
    setText('lr-nv-b', state.b.toFixed(2));

    if (state.selIdx == null) {
      setText('lr-nv-x1', '—'); setText('lr-nv-x2', '—');
      setText('lr-nv-z', '—');  setText('lr-nv-phat', '—');
      setPredMark(null);
      return;
    }
    const [x1, x2] = state.X[state.selIdx];
    const z = scoreOf(state.X[state.selIdx]);
    const p = sigmoid(z);
    setText('lr-nv-x1', x1.toFixed(2));
    setText('lr-nv-x2', x2.toFixed(2));
    setText('lr-nv-z', z.toFixed(2));
    setText('lr-nv-phat', p.toFixed(3));
    setPredMark(p >= 0.5 ? 1 : 0);
  }

  // ── Cross-entropy chart ─────────────────────────────────────────────────────
  function ceAt(p, yTrue) {
    p = Math.min(Math.max(p, 1e-6), 1 - 1e-6);
    return yTrue === 1 ? -Math.log(p) : -Math.log(1 - p);
  }
  function ceTraces() {
    const yT = state.ceLabel;
    const pp = [];
    for (let i = 0; i <= 200; i++) pp.push(0.001 + (0.998 * i) / 200);
    // The two terms of the formula are two curves: −ln p̂ (the y=1 branch) and
    // −ln(1−p̂) (the y=0 branch). The point's label selects one; bold the active
    // branch (blue, matching the highlighted formula term), leave the other faint.
    const ce1 = pp.map(p => Math.min(ceAt(p, 1), CE_YMAX + 0.5));
    const ce0 = pp.map(p => Math.min(ceAt(p, 0), CE_YMAX + 0.5));
    const activeIs1 = yT === 1;
    const active = { color: C_NEG, width: 3.5 };       // bold blue = the point's label
    const faint  = { color: '#bcd4e8', width: 1.5 };   // the other branch
    return [
      { x: pp, y: ce1, mode: 'lines', name: 'cross-entropy if y = 1',
        line: activeIs1 ? active : faint, hoverinfo: 'skip' },
      { x: pp, y: ce0, mode: 'lines', name: 'cross-entropy if y = 0',
        line: activeIs1 ? faint : active, hoverinfo: 'skip' },
      { x: [state.pHat], y: [Math.min(ceAt(state.pHat, yT), CE_YMAX)],
        mode: 'markers', name: 'selected point', showlegend: false,
        marker: { color: yT === 1 ? C_POS : C_NEG, size: 13, line: { color: '#fff', width: 2 } },
        text: [cePointHover()], hoverinfo: 'text',
        hoverlabel: { bgcolor: '#fff', bordercolor: '#bbb', font: { size: 12, color: '#222' } } },
    ];
  }

  // Hover text for the selected point: numbers always, plus the qualitative read for
  // the confident zones (p̂≤0.2 / ≥0.8) and the uncertain middle (0.4–0.6). The 0.2–0.4
  // and 0.6–0.8 gaps stay numbers-only. No on-chart annotations, so exploration is clean.
  function cePointHover() {
    const p = state.pHat, yT = state.ceLabel;
    let tag = '';
    if (p >= 0.4 && p <= 0.6) {
      tag = '<br>barely committed → middling loss';
    } else if (p <= 0.2) {
      tag = yT === 0 ? '<br>correct & confident → ~0 loss' : '<br>wrong & confident → loss → ∞';
    } else if (p >= 0.8) {
      tag = yT === 1 ? '<br>correct & confident → ~0 loss' : '<br>wrong & confident → loss → ∞';
    }
    return `p̂ = ${p.toFixed(2)},  CE = ${ceAt(p, yT).toFixed(2)}${tag}`;
  }

  function ceLayout() {
    return {
      height: 320,
      margin: { t: 12, r: 16, b: 44, l: 48 },
      xaxis: { title: 'predicted probability', range: [0, 1], tickformat: '.1f' },
      yaxis: { title: 'loss', range: [0, CE_YMAX] },
      legend: { orientation: 'h', x: 0.5, xanchor: 'center', y: 0.99, yanchor: 'top',
        bgcolor: 'rgba(255,255,255,0.65)' },
      paper_bgcolor: 'rgba(0,0,0,0)',
      plot_bgcolor: '#fafafa',
    };
  }

  // Highlight the active half of the full cross-entropy and mute the half the true
  // label zeroes out: y=1 keeps −ln p̂, y=0 keeps −ln(1−p̂).
  function updateCEFormula() {
    const t1 = document.getElementById('lr-ce-term1');
    const t2 = document.getElementById('lr-ce-term2');
    const sub = document.getElementById('lr-ce-sub');
    if (!t1 || !t2) return;
    const y1 = state.ceLabel === 1;
    t1.className = 'lr-ce-term ' + (y1 ? 'lr-ce-term--active' : 'lr-ce-term--muted');
    t2.className = 'lr-ce-term ' + (y1 ? 'lr-ce-term--muted' : 'lr-ce-term--active');
    if (sub) {
      sub.innerHTML = y1
        ? 'this point has y = 1, so the right term vanishes &rarr; CE = &minus;ln&#8202;p&#770;'
        : 'this point has y = 0, so the left term vanishes &rarr; CE = &minus;ln(1&minus;p&#770;)';
    }
  }

  function renderCE() {
    updateCEFormula();
    if (!state.ceReady) {
      Plotly.newPlot('lr-ce-chart', ceTraces(), ceLayout(), PLOTLY_CFG);
      state.ceReady = true;
    } else {
      Plotly.react('lr-ce-chart', ceTraces(), ceLayout());
    }
  }

  // ── Dataset loading ─────────────────────────────────────────────────────────
  let _allData = null;
  async function loadDataset(name) {
    if (!_allData) _allData = await getJSON('data/neural_network.json');
    const data = _allData[`${name}:200`];
    state.dataset = name;
    state.X = data.X;
    state.y = data.y;

    const fit = fitLogistic(state.X, state.y);
    state.w = fit.w; state.b = fit.b;

    // Seed the selection with the most-misclassified point if any, else the
    // most-confident one — so the neuron diagram starts populated.
    let best = 0, bestErr = -1;
    for (let i = 0; i < state.X.length; i++) {
      const err = Math.abs(sigmoid(scoreOf(state.X[i])) - state.y[i]);
      if (err > bestErr) { bestErr = err; best = i; }
    }
    state.lockedIdx = best;
    selectPoint(best);

    setText('lr-acc-val', (accuracy() * 100).toFixed(0) + '%');
    renderHook();
    renderSigmoid();
  }

  // Selecting a point drives everything: the neuron readout and the cross-entropy
  // curve, whose shape is fixed by the point's own true label and whose marker
  // sits at the point's own predicted probability — no manual sliders.
  function selectPoint(idx) {
    state.selIdx = idx;
    state.ceLabel = state.y[idx];
    state.pHat = Math.min(Math.max(sigmoid(scoreOf(state.X[idx])), 0.001), 0.999);
    updateNeuron();
    renderCE();
  }

  // ── Interaction ──────────────────────────────────────────────────────────────
  function nearestPoint(px, py, W, H) {
    let best = null, bestD = 14 * 14;  // pixel radius²
    for (let i = 0; i < state.X.length; i++) {
      const dx = toX(state.X[i][0], W) - px, dy = toY(state.X[i][1], H) - py;
      const d = dx * dx + dy * dy;
      if (d < bestD) { bestD = d; best = i; }
    }
    return best;
  }

  function wireControls() {
    // Dataset selector
    document.querySelectorAll('.lr-ds-btn').forEach(btn => {
      btn.addEventListener('click', () => {
        document.querySelectorAll('.lr-ds-btn').forEach(b => b.classList.remove('lr-ds-btn--active'));
        btn.classList.add('lr-ds-btn--active');
        loadDataset(btn.dataset.dataset);
      });
    });

    // Panel 1 sharpness slider: morph the output sigmoid(beta*z) from sigmoid
    // (beta=1) to a near-hard step (beta=12). Drives both the field and the curve.
    const betaSlider = document.getElementById('lr-beta');
    let rafPending = false;
    betaSlider.addEventListener('input', () => {
      // Slider position t∈[0,1] maps to sharpness on a log scale, β = e^(LN_BMAX·t):
      // t=0 is the sigmoid (β=1), t=1 a near-hard step (β≈BETA_MAX). The log map gives a
      // uniform feel and lets the top approach the β→∞ step limit (off the end of the track).
      state.beta = Math.exp(LN_BMAX * parseFloat(betaSlider.value));
      if (!rafPending) {
        rafPending = true;
        requestAnimationFrame(() => { rafPending = false; renderHook(); renderCurve(); });
      }
    });

    // Sigmoid canvas: hover previews the nearest point, click locks it in.
    const sig = document.getElementById('lr-sig-canvas');
    const idxFromEvent = e => {
      const rect = sig.getBoundingClientRect();
      const px = (e.clientX - rect.left) / rect.width * sig.width;
      const py = (e.clientY - rect.top) / rect.height * sig.height;
      return nearestPoint(px, py, sig.width, sig.height);
    };

    sig.addEventListener('mousemove', e => {
      const idx = idxFromEvent(e);
      sig.style.cursor = idx == null ? 'default' : 'pointer';
      const show = idx == null ? state.lockedIdx : idx;
      if (show !== state.selIdx) { selectPoint(show); renderSigmoid(); }
    });

    sig.addEventListener('mouseleave', () => {
      if (state.selIdx !== state.lockedIdx) { selectPoint(state.lockedIdx); renderSigmoid(); }
    });

    sig.addEventListener('click', e => {
      const idx = idxFromEvent(e);
      if (idx == null) return;
      state.lockedIdx = idx;
      selectPoint(idx);   // updates the neuron readout + cross-entropy curve
      renderSigmoid();    // redraw the selection rings
    });
  }

  // ── Bootstrap ─────────────────────────────────────────────────────────────
  let _booted = false;
  function bootstrap() {
    if (!_booted) {
      _booted = true;
      drawSigIcon();
      wireControls();
      renderCurve();
      loadDataset('blobs');
    } else {
      renderHook();
      renderSigmoid();
      renderCurve();
      if (_curveReady) Plotly.Plots.resize(document.getElementById('lr-curve-chart'));
      if (state.ceReady) Plotly.Plots.resize(document.getElementById('lr-ce-chart'));
    }
  }

  registerDemo('logistic_regression', { bootstrap });
})();
