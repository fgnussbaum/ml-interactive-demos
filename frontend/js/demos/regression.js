(function () {
  const canvas = document.getElementById('regression-canvas');
  const ctx = canvas.getContext('2d');
  const POINT_RADIUS = 8;
  const DRAG_THRESHOLD_SQ = 20 * 20;

  // matplotlib default color cycle
  const COLOR_LS = '#1f77b4';  // C0 blue  — OLS
  const COLOR_RR = '#ff7f0e';  // C1 orange — Robust / LAD
  const COLOR_PT = '#555';
  const COLOR_PT_DRAG = '#999';

  const SEED_POINTS = [
    [100, 320], [160, 295], [230, 278], [310, 255],
    [385, 235], [450, 215], [525, 198], [600, 182], [675, 162],
    [350, 425],  // outlier
  ];

  const state = {
    points: [],
    dragIndex: -1,
    lines: { ls: null, rr: null },
  };

  let _fitController = null;

  // ── Events ────────────────────────────────────────────────────────────────

  canvas.addEventListener('click', e => {
    const { x, y } = canvasPos(e);
    state.points.push([x, y]);
    refitAndDraw();
  });

  canvas.addEventListener('contextmenu', e => { e.preventDefault(); });

  canvas.addEventListener('mousedown', e => {
    if (e.button !== 2) return;
    const { x, y } = canvasPos(e);
    state.dragIndex = nearestPoint(x, y);
  });

  canvas.addEventListener('mousemove', e => {
    if (state.dragIndex === -1) return;
    const { x, y } = canvasPos(e);
    state.points[state.dragIndex] = [x, y];
    refitAndDraw();
  });

  canvas.addEventListener('mouseup', () => {
    if (state.dragIndex !== -1) { state.dragIndex = -1; refitAndDraw(); }
  });
  canvas.addEventListener('mouseleave', () => {
    if (state.dragIndex !== -1) { state.dragIndex = -1; refitAndDraw(); }
  });

  document.getElementById('show-ls').addEventListener('change', draw);
  document.getElementById('show-rr').addEventListener('change', draw);
  document.getElementById('show-devs').addEventListener('change', draw);

  document.getElementById('seed-btn').addEventListener('click', () => {
    state.points = SEED_POINTS.map(p => [...p]);
    refitAndDraw();
  });

  document.getElementById('clear-btn').addEventListener('click', () => {
    state.points = [];
    state.lines = { ls: null, rr: null };
    draw();
  });

  // ── Helpers ───────────────────────────────────────────────────────────────

  function canvasPos(e) {
    const rect = canvas.getBoundingClientRect();
    const scaleX = canvas.width / rect.width;
    const scaleY = canvas.height / rect.height;
    return {
      x: (e.clientX - rect.left) * scaleX,
      y: (e.clientY - rect.top) * scaleY,
    };
  }

  function nearestPoint(x, y) {
    let best = -1, bestDist = DRAG_THRESHOLD_SQ;
    state.points.forEach(([px, py], i) => {
      const d = (px - x) ** 2 + (py - y) ** 2;
      if (d < bestDist) { bestDist = d; best = i; }
    });
    return best;
  }

  // ── API ───────────────────────────────────────────────────────────────────

  async function refitAndDraw() {
    if (state.points.length < 2) {
      state.lines = { ls: null, rr: null };
      draw();
      return;
    }
    if (_fitController) _fitController.abort();
    _fitController = new AbortController();
    try {
      const res = await fetch('/api/regression/fit', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ points: state.points }),
        signal: _fitController.signal,
      });
      state.lines = await res.json();
      draw();
    } catch (e) {
      if (e.name !== 'AbortError') throw e;
    }
  }

  // ── Drawing ───────────────────────────────────────────────────────────────

  function draw() {
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    const showLs = document.getElementById('show-ls').checked;
    const showRr = document.getElementById('show-rr').checked;
    if (document.getElementById('show-devs').checked) drawResiduals(showLs, showRr);
    if (showLs) drawLine(state.lines.ls, COLOR_LS);
    if (showRr) drawLine(state.lines.rr, COLOR_RR);
    drawPoints();
    drawLossLabels(showLs, showRr);
  }

  function drawLossLabels(showLs, showRr) {
    const n = state.points.length;
    if (n < 2) return;
    // monospace + toFixed(1): decimal is always exactly 2 chars from the right edge;
    // split label / number into separate draws so each column stays at a fixed x.
    const fmt = v => v.toLocaleString('en-US', { minimumFractionDigits: 1, maximumFractionDigits: 1 });
    ctx.font = '15px monospace';
    const numX   = canvas.width - 14;   // number right-anchored here
    const labelX = numX - 150;          // label left-anchored here; 125px covers label + gap + widest number
    let y = 24;
    if (showLs && state.lines.ls) {
      const mse = state.lines.ls.residuals.reduce((s, r) => s + r * r, 0) / n;
      ctx.fillStyle = COLOR_LS;
      ctx.textAlign = 'left';  ctx.fillText('MSE loss:', labelX, y);
      ctx.textAlign = 'right'; ctx.fillText(fmt(mse), numX, y);
      y += 24;
    }
    if (showRr && state.lines.rr) {
      const lad = state.lines.rr.residuals.reduce((s, r) => s + Math.abs(r), 0) / n;
      ctx.fillStyle = COLOR_RR;
      ctx.textAlign = 'left';  ctx.fillText('LAD loss:', labelX, y);
      ctx.textAlign = 'right'; ctx.fillText(fmt(lad), numX, y);
    }
  }

  function drawLine(line, color) {
    if (!line) return;
    const { slope: m, intercept: b } = line;
    ctx.beginPath();
    ctx.moveTo(0, b);
    ctx.lineTo(canvas.width, canvas.width * m + b);
    ctx.strokeStyle = color;
    ctx.lineWidth = 3;
    ctx.setLineDash([]);
    ctx.stroke();
  }

  function drawResiduals(showLs, showRr) {
    [
      { line: state.lines.ls, color: COLOR_LS, dash: [8, 4], show: showLs },
      { line: state.lines.rr, color: COLOR_RR, dash: [2, 4], show: showRr },
    ].forEach(({ line, color, dash, show }) => {
      if (!line || !show) return;
      const { slope: m, intercept: b } = line;
      ctx.strokeStyle = color;
      ctx.lineWidth = 1.5;
      ctx.setLineDash(dash);
      state.points.forEach(([x, y]) => {
        ctx.beginPath();
        ctx.moveTo(x, y);
        ctx.lineTo(x, m * x + b);
        ctx.stroke();
      });
      ctx.setLineDash([]);
    });
  }

  function drawPoints() {
    state.points.forEach(([x, y], i) => {
      ctx.beginPath();
      ctx.arc(x, y, POINT_RADIUS, 0, Math.PI * 2);
      ctx.fillStyle = i === state.dragIndex ? COLOR_PT_DRAG : COLOR_PT;
      ctx.fill();
    });
  }

  // ── Formulas ──────────────────────────────────────────────────────────────

  function renderFormulas() {
    document.getElementById('formula-ols').innerHTML      = '<code>min<sub>β</sub> &frac12;n &sdot; &Sigma;<sub>i</sub> r<sub>i</sub>&sup2;</code>';
    document.getElementById('formula-lad').innerHTML      = '<code>min<sub>β</sub> &Sigma;<sub>i</sub> |r<sub>i</sub>|</code>';
    document.getElementById('formula-residual').innerHTML = '<code>r<sub>i</sub> = y<sub>i</sub> &minus; ŷ<sub>i</sub></code>';
  }

  // ── Loss function comparison plot ─────────────────────────────────────────

  function renderLossPlot() {
    const xs = [];
    for (let x = -2.5; x <= 2.5; x += 0.05) xs.push(Math.round(x * 100) / 100);
    Plotly.newPlot('regression-loss-plot', [
      {
        x: xs, y: xs.map(x => x * x),
        mode: 'lines', name: 'L2 (squared)',
        line: { color: COLOR_LS, width: 2.5 },
      },
      {
        x: xs, y: xs.map(x => Math.abs(x)),
        mode: 'lines', name: 'L1 (absolute)',
        line: { color: COLOR_RR, width: 2.5 },
      },
    ], {
      margin: { t: 10, b: 45, l: 55, r: 10 },
      height: 220,
      xaxis: { title: 'residual rᵢ', zeroline: true, zerolinecolor: '#ccc' },
      yaxis: { title: 'loss', zeroline: true, zerolinecolor: '#ccc' },
      legend: { orientation: 'h', x: 0, y: 1.15 },
      plot_bgcolor: '#fff',
      paper_bgcolor: '#fff',
    }, { responsive: true, displayModeBar: false });
  }

  renderFormulas();
  renderLossPlot();
})();
