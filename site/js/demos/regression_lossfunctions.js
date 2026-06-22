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
    [690, 430],  // outlier – bottom right
  ];

  const state = {
    points: [],
    dragIndex: -1,
    lines: { ls: null, rr: null },
  };

  const hoverState = { mse: false, lad: false };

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

  // Hover on loss cards — trigger canvas redraw
  const cardMSE = document.getElementById('rg-card-mse');
  const cardLAD = document.getElementById('rg-card-lad');
  cardMSE.addEventListener('mouseenter', () => { hoverState.mse = true;  draw(); });
  cardMSE.addEventListener('mouseleave', () => { hoverState.mse = false; draw(); });
  cardLAD.addEventListener('mouseenter', () => { hoverState.lad = true;  draw(); });
  cardLAD.addEventListener('mouseleave', () => { hoverState.lad = false; draw(); });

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

  // ── Fit (client-side) ─────────────────────────────────────────────────────

  function refitAndDraw() {
    if (state.points.length < 2) {
      state.lines = { ls: null, rr: null };
      draw();
      return;
    }
    const xs = state.points.map(p => p[0]);
    const ys = state.points.map(p => p[1]);
    state.lines = { ls: lineOLS(xs, ys), rr: lineLAD(xs, ys) };
    draw();
  }

  // ── Drawing ───────────────────────────────────────────────────────────────

  function draw() {
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    const showLs   = document.getElementById('show-ls').checked;
    const showRr   = document.getElementById('show-rr').checked;
    const showDevs = document.getElementById('show-devs').checked;

    if (hoverState.mse) {
      // OLS-only view: squares (always) + OLS residuals if checked, OLS line; LAD hidden
      drawSquares();
      if (showDevs) drawResiduals(true, false);
      drawLine(state.lines.ls, COLOR_LS);
    } else if (hoverState.lad) {
      // LAD-only view: LAD line + highlighted residuals; OLS hidden
      drawLADHighlight();
    } else {
      // Normal mode: respect both checkboxes
      if (showDevs) drawResiduals(showLs, showRr);
      if (showLs) drawLine(state.lines.ls, COLOR_LS);
      if (showRr) drawLine(state.lines.rr, COLOR_RR);
    }

    drawPoints();
    drawLossLabels(showLs, showRr);
  }

  // Draw filled+outlined squares whose one edge is the OLS residual line.
  // Direction (left/right of the data-point column) is chosen to minimise
  // overlap: points right of the data's x-midpoint extend left, others right.
  function drawSquares() {
    if (!state.lines.ls) return;
    const { slope: m, intercept: b } = state.lines.ls;
    const xs = state.points.map(p => p[0]);
    const midX = xs.length ? (Math.min(...xs) + Math.max(...xs)) / 2 : canvas.width / 2;

    state.points.forEach(([x, y]) => {
      const yPred = m * x + b;
      const r = Math.abs(y - yPred);
      if (r < 2) return;

      const canGoLeft  = x - r >= 0;
      const canGoRight = x + r <= canvas.width;
      let goLeft;
      if      (!canGoLeft && canGoRight)  goLeft = false;
      else if (canGoLeft  && !canGoRight) goLeft = true;
      else                                goLeft = x > midX;

      const rectX = goLeft ? x - r : x;
      const rectY = Math.min(y, yPred);

      ctx.fillStyle = 'rgba(31, 119, 180, 0.10)';
      ctx.fillRect(rectX, rectY, r, r);

      ctx.strokeStyle = COLOR_LS;
      ctx.lineWidth = 1.2;
      ctx.setLineDash([5, 3]);
      ctx.strokeRect(rectX, rectY, r, r);
      ctx.setLineDash([]);
    });
  }

  // Draw thicker orange dashed residual lines for the LAD fit (hover highlight).
  // Also draws the LAD line itself so the residuals have a visible anchor even
  // when the show-rr checkbox is off.
  function drawLADHighlight() {
    if (!state.lines.rr) return;
    drawLine(state.lines.rr, COLOR_RR);
    const { slope: m, intercept: b } = state.lines.rr;
    ctx.strokeStyle = COLOR_RR;
    ctx.lineWidth = 2.5;
    ctx.setLineDash([4, 3]);
    state.points.forEach(([x, y]) => {
      ctx.beginPath();
      ctx.moveTo(x, y);
      ctx.lineTo(x, m * x + b);
      ctx.stroke();
    });
    ctx.setLineDash([]);
  }

  function drawLossLabels(showLs, showRr) {
    const n = state.points.length;
    if (n < 2) return;
    const fmt = v => v.toLocaleString('en-US', { minimumFractionDigits: 1, maximumFractionDigits: 1 });
    ctx.font = '15px monospace';
    const numX   = canvas.width - 14;
    const labelX = numX - 150;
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
    const residualNote =
      '<div class="rg-formula-residual">' +
        '<em>r<sub>i</sub></em> = <em>y<sub>i</sub></em> &minus; ŷ<sub><em>i</em></sub>' +
        '&ensp;&mdash;&ensp; the residual/prediction error' +
      '</div>';
    document.getElementById('formula-ols').innerHTML =
      '<div class="rg-formula-display">' +
        'min<sub><em>&beta;</em></sub>&thinsp;&sum;<sub><em>i</em></sub>&thinsp;<em>r</em><sub><em>i</em></sub><sup>2</sup>' +
      '</div>' + residualNote;
    document.getElementById('formula-lad').innerHTML =
      '<div class="rg-formula-display">' +
        'min<sub><em>&beta;</em></sub>&thinsp;&sum;<sub><em>i</em></sub>&thinsp;|<em>r</em><sub><em>i</em></sub>|' +
      '</div>' + residualNote;
  }

  // ── Loss function comparison plot ─────────────────────────────────────────

  function renderLossPlot() {
    const xs = [];
    for (let x = -1.5; x <= 1.5; x += 0.05) xs.push(Math.round(x * 100) / 100);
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
      xaxis: { title: 'residual rᵢ', zeroline: true, zerolinecolor: '#ccc', range: [-1.5, 1.5] },
      yaxis: { title: 'loss', zeroline: true, zerolinecolor: '#ccc' },
      legend: { orientation: 'h', x: 0, y: 1.15 },
      plot_bgcolor: '#fff',
      paper_bgcolor: '#fff',
    }, PLOTLY_CFG);
  }

  renderFormulas();

  state.points = SEED_POINTS.map(p => [...p]);
  refitAndDraw();

  registerDemo('regression_lossfunctions', {
    bootstrap() {
      renderLossPlot();
    },
  });
})();
