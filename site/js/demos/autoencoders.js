(() => {
  const state = {
    loaded: false,
    data: null,
    bottleneck: 2,
    depth: 'medium',
    latentRevealed: false,
    anomalyRevealed: false,
    anomalyThreshold: null,
  };

  const BOTTLENECKS = [2, 4, 8, 16, 32];
  const DEPTHS = [['shallow', 'Shallow'], ['medium', 'Medium']];

  const N_FEATURES = 784;
  const INTERMEDIATE = 128;
  const ERR_VMAX = 150;   // fixed colorbar max; per-pixel errors above this saturate

  // Plotly's default categorical palette (matches the offline prototype).
  const CLASS_COLORS = [
    '#636EFA', '#EF553B', '#00CC96', '#AB63FA', '#FFA15A',
    '#19D3F3', '#FF6692', '#B6E880', '#FF97FF', '#FECB52',
  ];
  const NORMAL_COLOR  = '#636EFA';
  const ANOMALY_COLOR = '#EF553B';

  // Architecture-diagram palette + geometry (ported from
  // offline/explore/autoencoder_architecture.py).
  const ARCH = {
    IO: '#9aa7b2', ENCODER: '#00662c', DECODER: '#5aa17a',
    BOTTLENECK: '#e08a1e', FLOW: '#eef4f0',
    BAR_W: 0.26, H_MIN: 0.45, H_MAX: 4.0,
  };

  // ── architecture model ──────────────────────────────────────────────────────

  // Ordered layers (input … output) with a role for colouring.
  function buildLayers(bottleneck, depth) {
    const widths = depth === 'shallow'
      ? [N_FEATURES, bottleneck, N_FEATURES]
      : [N_FEATURES, INTERMEDIATE, bottleneck, INTERMEDIATE, N_FEATURES];
    const bnIdx = depth === 'shallow' ? 1 : 2;
    return widths.map((width, i) => {
      let role = 'encoder';
      if (i === 0 || i === widths.length - 1) role = 'io';
      else if (i === bnIdx) role = 'bottleneck';
      else if (i > bnIdx) role = 'decoder';
      return { width, role };
    });
  }

  // Total trainable params: Σ (fan_in·fan_out + fan_out) over weight layers.
  function nParams(layers) {
    let p = 0;
    for (let i = 0; i < layers.length - 1; i++) {
      p += layers[i].width * layers[i + 1].width + layers[i + 1].width;
    }
    return p;
  }

  // ── image rendering ─────────────────────────────────────────────────────────

  // Draw a 28×28 greyscale image (784 uint8 values) onto a canvas, inverted so
  // the garment is dark on a white background (matches matplotlib's gray_r).
  function drawImg(canvas, arr) {
    canvas.width = 28;
    canvas.height = 28;
    const ctx = canvas.getContext('2d');
    const img = ctx.createImageData(28, 28);
    for (let i = 0; i < 784; i++) {
      const v = 255 - arr[i];
      img.data[i * 4] = v;
      img.data[i * 4 + 1] = v;
      img.data[i * 4 + 2] = v;
      img.data[i * 4 + 3] = 255;
    }
    ctx.putImageData(img, 0, 0);
  }

  function makeCanvas(cls) {
    const c = document.createElement('canvas');
    c.className = cls;
    return c;
  }

  // Per-pixel error colormap: white (0) → orange → dark red (≥ ERR_VMAX).
  const ERR_STOPS = [[0, [255, 255, 255]], [0.5, [253, 174, 97]], [1, [165, 0, 38]]];
  function errColor(t) {
    for (let i = 1; i < ERR_STOPS.length; i++) {
      if (t <= ERR_STOPS[i][0]) {
        const [t0, c0] = ERR_STOPS[i - 1];
        const [t1, c1] = ERR_STOPS[i];
        const f = (t - t0) / (t1 - t0);
        return c0.map((c, k) => Math.round(c + (c1[k] - c) * f));
      }
    }
    return ERR_STOPS[ERR_STOPS.length - 1][1];
  }

  // Draw the |original − reconstruction| heatmap on a fixed [0, ERR_VMAX] scale.
  function drawErr(canvas, orig, recon) {
    canvas.width = 28;
    canvas.height = 28;
    const ctx = canvas.getContext('2d');
    const img = ctx.createImageData(28, 28);
    for (let i = 0; i < 784; i++) {
      const [r, g, b] = errColor(Math.min(1, Math.abs(orig[i] - recon[i]) / ERR_VMAX));
      img.data[i * 4] = r;
      img.data[i * 4 + 1] = g;
      img.data[i * 4 + 2] = b;
      img.data[i * 4 + 3] = 255;
    }
    ctx.putImageData(img, 0, 0);
  }

  // ── architecture diagram (SVG, redrawn on config change) ──────────────────────

  function renderArchitecture() {
    const layers = buildLayers(state.bottleneck, state.depth);
    const n = layers.length;
    const bnIdx = layers.findIndex((l) => l.role === 'bottleneck');

    // Fixed x-positions so the footprint is identical across depths: input and
    // output pinned to the edges, bottleneck in the centre. Shallow funnels the
    // edges straight to the bottleneck; medium inserts the 128-wide hidden layers.
    const X_MAX = 4;
    const xs = state.depth === 'shallow' ? [0, X_MAX / 2, X_MAX] : [0, 1, 2, 3, 4];

    // Fixed height scale anchored to 2..784 (NOT the selected config), so the I/O
    // and hidden bars stay constant and only the bottleneck bar grows with its size.
    const logLo = Math.log(2);
    const logHi = Math.log(N_FEATURES);
    const scaledH = (w) => ARCH.H_MIN
      + (Math.log(w) - logLo) / (logHi - logLo) * (ARCH.H_MAX - ARCH.H_MIN);
    const hs = layers.map((l) => scaledH(l.width));

    // data → SVG coordinate mapping (data y is up, SVG y is down); fixed viewBox
    const minX = -0.8;
    const maxX = X_MAX + 0.8;
    const yTop = 3.3;
    const yBottom = -3.0;
    const W = maxX - minX;
    const H = yTop - yBottom;
    const X = (x) => (x - minX).toFixed(3);
    const Y = (y) => (yTop - y).toFixed(3);
    const colorOf = (role) => ARCH[role.toUpperCase()];

    let s = `<svg viewBox="0 0 ${W.toFixed(3)} ${H.toFixed(3)}" `
      + `preserveAspectRatio="xMidYMid meet" class="ae-arch-svg">`;

    // funnel trapezoids between consecutive layers
    for (let i = 0; i < n - 1; i++) {
      const xr = xs[i] + ARCH.BAR_W / 2;
      const xl = xs[i + 1] - ARCH.BAR_W / 2;
      const h0 = hs[i] / 2;
      const h1 = hs[i + 1] / 2;
      s += `<polygon points="${X(xr)},${Y(h0)} ${X(xl)},${Y(h1)} `
        + `${X(xl)},${Y(-h1)} ${X(xr)},${Y(-h0)}" fill="${ARCH.FLOW}"/>`;
    }

    // layer bars + dimension labels
    layers.forEach((l, i) => {
      const h = hs[i];
      s += `<rect x="${X(xs[i] - ARCH.BAR_W / 2)}" y="${Y(h / 2)}" `
        + `width="${ARCH.BAR_W}" height="${h.toFixed(3)}" `
        + `fill="${colorOf(l.role)}" stroke="#fff" stroke-width="0.03"/>`;
      s += `<text x="${X(xs[i])}" y="${Y(h / 2 + 0.12)}" text-anchor="middle" `
        + `font-size="0.34" font-weight="700" fill="${colorOf(l.role)}">${l.width}</text>`;
    });

    // bottleneck callout (top-centre, clear of the tall I/O bars)
    const xb = xs[bnIdx];
    const aBot = hs[bnIdx] / 2 + 0.6;
    s += `<text x="${X(xb)}" y="${Y(2.6)}" text-anchor="middle" `
      + `font-size="0.32" font-weight="700" fill="${ARCH.BOTTLENECK}">bottleneck</text>`;
    s += `<line x1="${X(xb)}" y1="${Y(2.35)}" x2="${X(xb)}" y2="${Y(aBot + 0.16)}" `
      + `stroke="${ARCH.BOTTLENECK}" stroke-width="0.045"/>`;
    s += `<polygon points="${X(xb)},${Y(aBot)} ${X(xb - 0.09)},${Y(aBot + 0.17)} `
      + `${X(xb + 0.09)},${Y(aBot + 0.17)}" fill="${ARCH.BOTTLENECK}"/>`;

    // encoder / decoder brackets
    const yBr = -2.45;
    s += `<line x1="${X(xs[0] - ARCH.BAR_W / 2)}" y1="${Y(yBr)}" x2="${X(xb)}" y2="${Y(yBr)}" `
      + `stroke="${ARCH.ENCODER}" stroke-width="0.05"/>`;
    s += `<line x1="${X(xb)}" y1="${Y(yBr)}" x2="${X(xs[n - 1] + ARCH.BAR_W / 2)}" y2="${Y(yBr)}" `
      + `stroke="${ARCH.DECODER}" stroke-width="0.05"/>`;
    s += `<text x="${X(xb / 2)}" y="${Y(yBr - 0.5)}" text-anchor="middle" `
      + `font-size="0.34" font-weight="700" fill="${ARCH.ENCODER}">Encoder</text>`;
    s += `<text x="${X((xb + xs[n - 1]) / 2)}" y="${Y(yBr - 0.5)}" text-anchor="middle" `
      + `font-size="0.34" font-weight="700" fill="${ARCH.DECODER}">Decoder</text>`;

    s += '</svg>';
    document.getElementById('ae-arch').innerHTML = s;
  }

  // ── Panel 1: data strip ───────────────────────────────────────────────────

  function renderDataRow() {
    const { images, labels } = state.data.compression.samples;
    const names = state.data.class_names;
    const host = document.getElementById('ae-data-row');
    host.innerHTML = '';
    images.forEach((arr, i) => {
      const cell = document.createElement('div');
      cell.className = 'ae-cell';
      const cv = makeCanvas('ae-thumb');
      drawImg(cv, arr);
      const cap = document.createElement('span');
      cap.className = 'ae-cap';
      cap.textContent = names[labels[i]];
      cell.append(cv, cap);
      host.appendChild(cell);
    });
  }

  // ── Panel 2: reconstruction grid ──────────────────────────────────────────

  // Build the 3-row grid (class names · originals · reconstructions) once; the
  // recon canvases are redrawn in place as the model changes.
  let _reconCanvases = [];
  let _errCanvases = [];
  function buildReconGrid() {
    const { images, labels } = state.data.compression.samples;
    const names = state.data.class_names;
    const grid = document.getElementById('ae-recon-grid');
    grid.innerHTML = '';
    grid.style.gridTemplateColumns = `auto repeat(${images.length}, 1fr)`;
    _reconCanvases = [];
    _errCanvases = [];

    const addLabel = (text, cls) => {
      const el = document.createElement('div');
      el.className = `ae-grid-rowlabel ${cls || ''}`;
      el.textContent = text;
      grid.appendChild(el);
    };

    // Row 1: class names
    grid.appendChild(document.createElement('div'));
    images.forEach((_, i) => {
      const el = document.createElement('div');
      el.className = 'ae-grid-colhead';
      el.textContent = names[labels[i]];
      grid.appendChild(el);
    });

    // Row 2: originals
    addLabel('Original');
    images.forEach((arr) => {
      const cv = makeCanvas('ae-grid-img');
      drawImg(cv, arr);
      grid.appendChild(cv);
    });

    // Row 3: reconstructions
    addLabel('Reconstructed', 'ae-rowlabel-accent');
    images.forEach(() => {
      const cv = makeCanvas('ae-grid-img');
      grid.appendChild(cv);
      _reconCanvases.push(cv);
    });

    // Row 4: per-pixel error heatmap
    addLabel('Error', 'ae-rowlabel-accent');
    images.forEach(() => {
      const cv = makeCanvas('ae-grid-img');
      grid.appendChild(cv);
      _errCanvases.push(cv);
    });
  }

  function renderReconstruction() {
    const key = `b${state.bottleneck}_${state.depth}`;
    const model = state.data.compression.models[key];
    const origs = state.data.compression.samples.images;
    model.reconstructions.forEach((arr, i) => {
      drawImg(_reconCanvases[i], arr);
      drawErr(_errCanvases[i], origs[i], arr);
    });

    document.getElementById('ae-mse').textContent = model.mse.toFixed(4);
    document.getElementById('ae-params').textContent =
      nParams(buildLayers(state.bottleneck, state.depth)).toLocaleString();
    const ratio = Math.round(784 / state.bottleneck);
    document.getElementById('ae-compression').innerHTML =
      `784 &rarr; ${state.bottleneck}`;
    document.querySelector('#ae-compression + .ae-stat-lbl').textContent =
      `compression (${ratio}×)`;
  }

  // ── Panel 2: latent scatter ───────────────────────────────────────────────

  // Scatter `pts` ([[x, y], …]) coloured by class, with a centroid label per
  // class (legend dropped to keep the two side-by-side plots wide).
  function latentScatter(divId, pts, axisTitles) {
    const labels = state.data.compression.latent.labels;
    const names = state.data.class_names;
    const nClasses = names.length;

    const xs = Array.from({ length: nClasses }, () => []);
    const ys = Array.from({ length: nClasses }, () => []);
    pts.forEach(([a, b], i) => {
      const c = labels[i];
      xs[c].push(a);
      ys[c].push(b);
    });

    const traces = [];
    const annotations = [];
    for (let c = 0; c < nClasses; c++) {
      if (!xs[c].length) continue;
      traces.push({
        x: xs[c], y: ys[c],
        type: 'scatter', mode: 'markers',
        name: names[c],
        marker: { color: CLASS_COLORS[c % CLASS_COLORS.length], size: 5, opacity: 0.6, line: { width: 0 } },
        hovertemplate: `${names[c]}<extra></extra>`,
      });
      const cx = xs[c].reduce((a, b) => a + b, 0) / xs[c].length;
      const cy = ys[c].reduce((a, b) => a + b, 0) / ys[c].length;
      annotations.push({
        x: cx, y: cy, text: names[c], showarrow: false,
        font: { size: 10, color: '#222' },
        bgcolor: 'rgba(255,255,255,0.7)', borderpad: 1,
      });
    }

    Plotly.react(divId, traces, {
      height: 420,
      margin: { t: 10, b: 45, l: 45, r: 10 },
      xaxis: { title: axisTitles[0], zeroline: false },
      yaxis: { title: axisTitles[1], zeroline: false },
      showlegend: false,
      annotations,
    }, PLOTLY_CFG);
  }

  // Shared horizontal legend below both scatters (built once).
  function buildLatentLegend() {
    const host = document.getElementById('ae-latent-legend');
    if (host.childElementCount) return;
    state.data.class_names.forEach((name, c) => {
      const item = document.createElement('span');
      item.className = 'ae-legend-item';
      item.innerHTML = `<span class="ae-legend-swatch" `
        + `style="background:${CLASS_COLORS[c % CLASS_COLORS.length]}"></span>${name}`;
      host.appendChild(item);
    });
  }

  function renderLatent() {
    if (!state.latentRevealed) return;
    const cfg = state.data.compression.latent.configs[`b${state.bottleneck}_${state.depth}`];
    latentScatter('ae-latent-feat2', cfg.feat2, ['Latent dim 0', 'Latent dim 1']);
    latentScatter('ae-latent-tsne', cfg.tsne, ['t-SNE 1', 't-SNE 2']);
    buildLatentLegend();
  }

  // ── Panel 3: anomaly ──────────────────────────────────────────────────────

  function computeAnomalyStats(threshold) {
    const { per_sample_mse, labels, anomaly_class } = state.data.anomaly;
    let tp = 0, fp = 0, totalAnom = 0, totalNormal = 0;
    per_sample_mse.forEach((mse, i) => {
      if (labels[i] === anomaly_class) { totalAnom++; if (mse >= threshold) tp++; }
      else { totalNormal++; if (mse >= threshold) fp++; }
    });
    return {
      recall: totalAnom ? tp / totalAnom : 0,
      fpr: totalNormal ? fp / totalNormal : 0,
    };
  }

  function updateAnomalyThreshold(t) {
    state.anomalyThreshold = t;
    const { recall, fpr } = computeAnomalyStats(t);
    document.getElementById('ae-recall').textContent = (recall * 100).toFixed(0) + '%';
    document.getElementById('ae-fpr').textContent = (fpr * 100).toFixed(0) + '%';
    Plotly.relayout('ae-anomaly-hist', {
      'shapes[0].x0': t,
      'shapes[0].x1': t,
      'annotations[0].x': t,
      'annotations[0].text': `  threshold = ${t.toFixed(4)}`,
    });
  }

  function renderAnomalyStats() {
    const a = state.data.anomaly;
    document.getElementById('ae-recall').textContent = (a.recall * 100).toFixed(0) + '%';
    document.getElementById('ae-fpr').textContent = (a.fpr * 100).toFixed(0) + '%';
    document.getElementById('ae-normal-mse').textContent = a.normal_mean_mse.toFixed(3);
    document.getElementById('ae-anom-mse').textContent = a.anomaly_mean_mse.toFixed(3);
  }

  function renderAnomalyHist() {
    const a = state.data.anomaly;
    if (state.anomalyThreshold === null) state.anomalyThreshold = a.threshold;
    const t = state.anomalyThreshold;

    const normal = [], anomaly = [];
    a.per_sample_mse.forEach((v, i) => {
      (a.labels[i] === a.anomaly_class ? anomaly : normal).push(v);
    });

    const maxV = Math.max(...a.per_sample_mse) * 1.02;
    const bins = { start: 0, end: maxV, size: maxV / 55 };

    Plotly.react('ae-anomaly-hist', [
      {
        x: normal, type: 'histogram', name: 'Clothing (normal)',
        marker: { color: NORMAL_COLOR }, opacity: 0.65, xbins: bins,
      },
      {
        x: anomaly, type: 'histogram', name: 'Bag (anomaly)',
        marker: { color: ANOMALY_COLOR }, opacity: 0.65, xbins: bins,
      },
    ], {
      height: 340,
      barmode: 'overlay',
      margin: { t: 10, b: 50, l: 55, r: 20 },
      xaxis: { title: 'Reconstruction MSE (per image)', zeroline: false, range: [0, maxV] },
      yaxis: { title: 'Count' },
      showlegend: true,
      legend: { x: 0.98, y: 0.5, xanchor: 'right', yanchor: 'middle', bgcolor: 'rgba(255,255,255,0.7)', font: { size: 11 } },
      shapes: [{
        type: 'line', x0: t, x1: t, y0: 0, y1: 1, yref: 'paper',
        line: { color: '#222', dash: 'dash', width: 1.5 },
      }],
      annotations: [{
        x: t, y: 0.98, yref: 'paper', xanchor: 'left', yanchor: 'top',
        text: `  threshold = ${t.toFixed(4)}`, showarrow: false,
        font: { color: '#222', size: 10 },
      }],
    }, PLOTLY_CFG);

    if (!document.getElementById('ae-threshold-slider')) {
      const row = document.createElement('div');
      row.className = 'ae-threshold-row';
      const label = document.createElement('span');
      label.className = 'ae-threshold-label';
      label.innerHTML = `Threshold: <span id="ae-threshold-val">${t.toFixed(4)}</span>`;
      const slider = document.createElement('input');
      slider.type = 'range';
      slider.id = 'ae-threshold-slider';
      slider.min = 0;
      slider.max = maxV;
      slider.step = maxV / 500;
      slider.value = t;
      slider.addEventListener('input', () => {
        const newT = parseFloat(slider.value);
        document.getElementById('ae-threshold-val').textContent = newT.toFixed(4);
        updateAnomalyThreshold(newT);
      });
      row.append(label, slider);
      document.getElementById('ae-anomaly-hist').insertAdjacentElement('afterend', row);
    }
  }

  // One group = a 3-row grid (original · reconstruction+MSE · error heatmap).
  // Both groups use the same drawErr scale, so the heatmaps are directly comparable.
  function buildAnomGroup(hostId, imgs, recs, mses, accentMse) {
    const grid = document.getElementById(hostId);
    grid.innerHTML = '';
    grid.style.gridTemplateColumns = `auto repeat(${imgs.length}, 1fr)`;

    const rows = [
      { label: 'Original',      kind: 'orig',  accent: false },
      { label: 'Reconstructed', kind: 'recon', accent: true },
      { label: 'Error',         kind: 'err',   accent: true },
    ];

    rows.forEach((row) => {
      const lbl = document.createElement('div');
      lbl.className = 'ae-grid-rowlabel' + (row.accent ? ' ae-rowlabel-accent' : '');
      lbl.textContent = row.label;
      grid.appendChild(lbl);
      imgs.forEach((img, i) => {
        const cell = document.createElement('div');
        cell.className = 'ae-cell';
        const cv = makeCanvas('ae-grid-img');
        if (row.kind === 'orig') drawImg(cv, img);
        else if (row.kind === 'recon') drawImg(cv, recs[i]);
        else drawErr(cv, img, recs[i]);
        cell.appendChild(cv);
        if (row.kind === 'recon') {
          const cap = document.createElement('span');
          cap.className = 'ae-mse-cap' + (accentMse ? ' ae-mse-cap-accent' : '');
          cap.textContent = mses[i].toFixed(3);
          cell.appendChild(cap);
        }
        grid.appendChild(cell);
      });
    });
  }

  function renderAnomalyGrid() {
    const g = state.data.anomaly.grid;
    buildAnomGroup('ae-anom-grid-bag', g.anomaly_images, g.anomaly_recons, g.anomaly_mse, true);
    buildAnomGroup('ae-anom-grid-normal', g.normal_images, g.normal_recons, g.normal_mse, false);
  }

  // ── controls ──────────────────────────────────────────────────────────────

  function buildControls() {
    const bnHost = document.getElementById('ae-bn-buttons');
    bnHost.innerHTML = '';
    BOTTLENECKS.forEach((bn) => {
      const b = document.createElement('button');
      b.textContent = bn;
      b.classList.toggle('active', bn === state.bottleneck);
      b.addEventListener('click', () => {
        state.bottleneck = bn;
        [...bnHost.children].forEach((c, i) => c.classList.toggle('active', BOTTLENECKS[i] === bn));
        renderArchitecture();
        renderReconstruction();
        renderLatent();
      });
      bnHost.appendChild(b);
    });

    const dHost = document.getElementById('ae-depth-buttons');
    dHost.innerHTML = '';
    DEPTHS.forEach(([id, label]) => {
      const b = document.createElement('button');
      b.textContent = label;
      b.classList.toggle('active', id === state.depth);
      b.addEventListener('click', () => {
        state.depth = id;
        [...dHost.children].forEach((c, i) => c.classList.toggle('active', DEPTHS[i][0] === id));
        renderArchitecture();
        renderReconstruction();
        renderLatent();
      });
      dHost.appendChild(b);
    });
  }

  // ── init ──────────────────────────────────────────────────────────────────

  async function init() {
    state.data = await getJSON('data/autoencoders.json');

    renderDataRow();
    buildReconGrid();
    buildControls();
    renderArchitecture();
    renderReconstruction();
    renderLatent();

    document.getElementById('ae-btn-latent').addEventListener('click', () => {
      state.latentRevealed = !state.latentRevealed;
      const btn = document.getElementById('ae-btn-latent');
      btn.classList.toggle('active', state.latentRevealed);
      btn.textContent = state.latentRevealed
        ? 'Hide the latent space ▲'
        : 'Look inside the latent space ▼';
      document.getElementById('ae-latent-panel').classList.toggle('hidden', !state.latentRevealed);
      if (state.latentRevealed) renderLatent();
    });

    document.getElementById('ae-btn-reveal').addEventListener('click', () => {
      state.anomalyRevealed = true;
      document.getElementById('ae-btn-reveal').classList.add('hidden');
      document.getElementById('ae-anomaly-panel').classList.remove('hidden');
      renderAnomalyStats();
      renderAnomalyHist();
      renderAnomalyGrid();
    });

    state.loaded = true;
  }

  registerDemo('autoencoders', { bootstrap: () => {
    if (!state.loaded) init();
  } });
})();
