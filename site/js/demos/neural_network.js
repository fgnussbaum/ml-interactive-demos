(function () {
  'use strict';

  // ── Constants ──────────────────────────────────────────────────────────
  const GRID        = 35;   // boundary heatmap resolution
  const NEURON_GRID = 20;   // neuron heatmap resolution
  const ANIM_MS     = 80;   // ms between epoch steps when running
  const MAX_LAYERS  = 5;
  const MAX_NEURONS = 8;
  const MIN_NEURONS = 1;
  const DATA_RANGE  = 6;    // data occupies [-6, 6]²

  const LR_VALUES = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0];
  const BS_VALUES = [1, 4, 8, 16, 32];

  // ── State ──────────────────────────────────────────────────────────────
  const state = {
    dataset: 'xor',
    splitRatio: 0.70,
    showTest: false,
    activation: 'relu',
    hiddenLayers: [2],
    lr: 0.03,
    batchSize: 16,
    net: null,
    trainX: [], trainY: [],
    testX:  [], testY:  [],
    epoch: 0,
    trainLosses: [],
    testLosses:  [],
    isRunning: false,
    animTimer: null,
    lossReady: false,
    synapseLines: [],   // flat array matching W[l][i][j] iteration order
  };

  // ── Dataset cache (committed; fetched once) ────────────────────────────
  let _allData = null;

  async function fetchDataset(name, n) {
    if (!_allData) _allData = await getJSON('data/neural_network.json');
    return _allData[`${name}:${n}`];
  }

  function splitData({ X, y }, ratio) {
    const n = X.length;
    const idx = Array.from({ length: n }, (_, i) => i);
    for (let i = n - 1; i > 0; i--) {
      const j = Math.floor(Math.random() * (i + 1));
      [idx[i], idx[j]] = [idx[j], idx[i]];
    }
    const cut     = Math.floor(n * ratio);
    const trainIdx = idx.slice(0, cut);
    const testIdx  = idx.slice(cut);
    return {
      trainX: trainIdx.map(i => X[i]),
      trainY: trainIdx.map(i => y[i]),
      testX:  testIdx.map(i => X[i]),
      testY:  testIdx.map(i => y[i]),
    };
  }

  // ── MLP ────────────────────────────────────────────────────────────────
  class MLP {
    constructor(hiddenLayers, activation) {
      this.activation = activation;
      const sizes = [2, ...hiddenLayers, 1];
      this.W = [];
      this.b = [];
      for (let l = 0; l < sizes.length - 1; l++) {
        const fanIn  = sizes[l];
        const fanOut = sizes[l + 1];
        const scale  = activation === 'relu' ? Math.sqrt(2 / fanIn) : Math.sqrt(1 / fanIn);
        this.W.push(Array.from({ length: fanOut }, () =>
          Array.from({ length: fanIn }, () => randn() * scale)
        ));
        this.b.push(new Array(fanOut).fill(0));
      }
    }

    actFn(z) {
      switch (this.activation) {
        case 'relu':    return z > 0 ? z : 0;
        case 'tanh':    return Math.tanh(z);
        case 'sigmoid': return 1 / (1 + Math.exp(-z));
        case 'linear':  return z;
      }
    }

    actDeriv(z) {
      switch (this.activation) {
        case 'relu':    return z > 0 ? 1 : 0;
        case 'tanh':    { const t = Math.tanh(z); return 1 - t * t; }
        case 'sigmoid': { const s = 1 / (1 + Math.exp(-z)); return s * (1 - s); }
        case 'linear':  return 1;
      }
    }

    forward(x) {
      const acts = [x];
      const zs   = [];
      let a = x;
      for (let l = 0; l < this.W.length; l++) {
        const z = this.W[l].map((row, i) => row.reduce((s, w, j) => s + w * a[j], 0) + this.b[l][i]);
        zs.push(z);
        const isLast = l === this.W.length - 1;
        a = z.map(v => isLast ? sigmoid(v) : this.actFn(v));
        acts.push(a);
      }
      return { acts, zs };
    }

    predict(x) {
      return this.forward(x).acts[this.W.length][0];
    }

    neuronActivation(x, layer, neuron) {
      let a = x;
      for (let l = 0; l < this.W.length; l++) {
        const z = this.W[l].map((row, i) => row.reduce((s, w, j) => s + w * a[j], 0) + this.b[l][i]);
        const isLast = l === this.W.length - 1;
        a = z.map(v => isLast ? sigmoid(v) : this.actFn(v));
        if (l === layer) return a[neuron];
      }
      return 0;
    }

    trainBatch(xs, ys, lr) {
      const n  = xs.length;
      const dW = this.W.map(W => W.map(row => row.map(() => 0)));
      const db = this.b.map(b => b.map(() => 0));

      for (let s = 0; s < n; s++) {
        const { acts, zs } = this.forward(xs[s]);
        const nL = this.W.length;
        let delta = [acts[nL][0] - ys[s]];

        for (let l = nL - 1; l >= 0; l--) {
          const aIn = acts[l];
          for (let i = 0; i < delta.length; i++) {
            for (let j = 0; j < aIn.length; j++) dW[l][i][j] += delta[i] * aIn[j];
            db[l][i] += delta[i];
          }
          if (l > 0) {
            const nd = new Array(aIn.length).fill(0);
            for (let j = 0; j < aIn.length; j++) {
              for (let i = 0; i < delta.length; i++) nd[j] += this.W[l][i][j] * delta[i];
              nd[j] *= this.actDeriv(zs[l - 1][j]);
            }
            delta = nd;
          }
        }
      }

      for (let l = 0; l < this.W.length; l++) {
        for (let i = 0; i < this.W[l].length; i++) {
          for (let j = 0; j < this.W[l][i].length; j++) this.W[l][i][j] -= lr * dW[l][i][j] / n;
          this.b[l][i] -= lr * db[l][i] / n;
        }
      }
    }

    binaryLoss(xs, ys) {
      let sum = 0;
      for (let i = 0; i < xs.length; i++) {
        const p = Math.min(Math.max(this.predict(xs[i]), 1e-7), 1 - 1e-7);
        sum += -(ys[i] * Math.log(p) + (1 - ys[i]) * Math.log(1 - p));
      }
      return sum / xs.length;
    }
  }

  function sigmoid(z) { return 1 / (1 + Math.exp(-z)); }
  function randn() {
    const u = Math.random(), v = Math.random();
    return Math.sqrt(-2 * Math.log(u + 1e-12)) * Math.cos(2 * Math.PI * v);
  }

  // ── Dataset preview thumbnails ─────────────────────────────────────────
  function drawPreview(canvas, { X, y }) {
    const ctx = canvas.getContext('2d');
    const W = canvas.width, H = canvas.height;
    const pad = 4;
    ctx.fillStyle = '#f8f8f8';
    ctx.fillRect(0, 0, W, H);
    const toX = v => pad + ((v + DATA_RANGE) / (2 * DATA_RANGE)) * (W - 2 * pad);
    const toY = v => (H - pad) - ((v + DATA_RANGE) / (2 * DATA_RANGE)) * (H - 2 * pad);
    X.forEach((pt, i) => {
      const cx = toX(pt[0]), cy = toY(pt[1]);
      ctx.fillStyle = y[i] === 0 ? '#3a7fc1' : '#e07b39';
      ctx.beginPath();
      if (y[i] === 0) ctx.arc(cx, cy, 2, 0, 2 * Math.PI);
      else            ctx.rect(cx - 2, cy - 2, 4, 4);
      ctx.fill();
    });
  }

  function initPreviews() {
    ['blobs', 'xor', 'circle', 'spiral', 'moons', 'checkerboard', 'star'].forEach(ds => {
      const canvas = document.getElementById(`nn-prev-${ds}`);
      if (!canvas) return;
      fetchDataset(ds, 120).then(data => drawPreview(canvas, data));
    });
  }

  // ── Network diagram ────────────────────────────────────────────────────
  // Columns (input · hidden×N · output) are flat siblings, top-aligned via a
  // fixed-height head so the top neuron of every layer sits on one line. The
  // hidden-layers bracket is an absolute overlay positioned by JS to span the
  // x-range of the hidden columns.
  function buildDiagram() {
    const container = document.getElementById('nn-network-diagram');
    container.innerHTML = '';
    state.synapseLines = [];

    container.appendChild(makeInputCol());
    state.hiddenLayers.forEach((nNeurons, li) => {
      container.appendChild(makeHiddenCol(li, nNeurons));
    });
    container.appendChild(makeOutputCol());

    // Hidden-layers bracket overlay (absolute, positioned in positionBracket)
    container.appendChild(makeBracket());

    // SVG synapse overlay (behind neurons, z-index: 0)
    const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
    svg.id = 'nn-synapse-svg';
    svg.setAttribute('class', 'nn-synapse-svg');
    container.appendChild(svg);

    // Static input neuron gradients
    drawInputNeuron(document.getElementById('nn-input-x'), 0);
    drawInputNeuron(document.getElementById('nn-input-y'), 1);

    // Overlays need layout measurements — defer two frames
    requestAnimationFrame(() => requestAnimationFrame(() => drawSynapses()));
  }

  function makeColHead() {
    const head = document.createElement('div');
    head.className = 'nn-col-head';
    return head;
  }

  function makeInputCol() {
    const el = document.createElement('div');
    el.className = 'nn-col';

    const head = makeColHead();
    const lbl = document.createElement('div');
    lbl.className = 'nn-col-label nn-col-label--input';
    lbl.textContent = 'Input';
    head.appendChild(lbl);
    el.appendChild(head);

    const grp = document.createElement('div');
    grp.className = 'nn-neuron-group';

    ['x', 'y'].forEach(feat => {
      const wrap = document.createElement('div');
      wrap.style.cssText = 'display:flex;flex-direction:column;align-items:center;';

      const canvas = document.createElement('canvas');
      canvas.className = 'nn-neuron';
      canvas.id = `nn-input-${feat}`;
      canvas.width = canvas.height = 48;
      canvas.title = `Input: ${feat}`;
      wrap.appendChild(canvas);

      const lf = document.createElement('div');
      lf.style.cssText = 'font-size:0.7rem;color:#555;margin-top:2px;';
      lf.textContent = feat;
      wrap.appendChild(lf);

      grp.appendChild(wrap);
    });

    el.appendChild(grp);
    return el;
  }

  function makeHiddenCol(li, nNeurons) {
    const el = document.createElement('div');
    el.className = 'nn-col';
    el.dataset.layer = li;

    // +/- neuron buttons sit in the head, just above the top neuron
    const head = makeColHead();
    const btnRow = document.createElement('div');
    btnRow.className = 'nn-neuron-btn-row';

    const addBtn = document.createElement('button');
    addBtn.className = 'nn-neuron-btn';
    addBtn.textContent = '+';
    addBtn.title = 'Add neuron';
    addBtn.disabled = nNeurons >= MAX_NEURONS;
    addBtn.addEventListener('click', () => {
      if (state.hiddenLayers[li] < MAX_NEURONS) { state.hiddenLayers[li]++; resetNet(); }
    });

    const remBtn = document.createElement('button');
    remBtn.className = 'nn-neuron-btn';
    remBtn.textContent = '−';
    remBtn.title = 'Remove neuron';
    remBtn.disabled = nNeurons <= MIN_NEURONS;
    remBtn.addEventListener('click', () => {
      if (state.hiddenLayers[li] > MIN_NEURONS) { state.hiddenLayers[li]--; resetNet(); }
    });

    btnRow.append(addBtn, remBtn);
    head.appendChild(btnRow);
    el.appendChild(head);

    const grp = document.createElement('div');
    grp.className = 'nn-neuron-group';
    for (let ni = 0; ni < nNeurons; ni++) {
      const c = document.createElement('canvas');
      c.className = 'nn-neuron';
      c.id = `nn-neuron-${li}-${ni}`;
      c.width = c.height = 48;
      c.title = `L${li + 1} neuron ${ni + 1}`;
      grp.appendChild(c);
    }
    el.appendChild(grp);

    return el;
  }

  function makeOutputCol() {
    const el = document.createElement('div');
    el.className = 'nn-col';

    const head = makeColHead();
    const lbl = document.createElement('div');
    lbl.className = 'nn-col-label';
    lbl.textContent = 'Output';
    head.appendChild(lbl);
    el.appendChild(head);

    const c = document.createElement('canvas');
    c.className = 'nn-neuron';
    c.id = 'nn-output-neuron';
    c.width = c.height = 48;
    c.title = 'Output: class probability';
    el.appendChild(c);

    return el;
  }

  // Hidden-layers bracket: layer +/- controls above a span line. Sized/placed
  // by positionBracket() so its outer feet align with the outer hidden columns.
  function makeBracket() {
    const el = document.createElement('div');
    el.className = 'nn-bracket';
    el.id = 'nn-bracket';

    const header = document.createElement('div');
    header.className = 'nn-bracket-header';

    const addBtn = document.createElement('button');
    addBtn.className = 'nn-bracket-btn';
    addBtn.textContent = '+';
    addBtn.title = 'Add hidden layer';
    addBtn.disabled = state.hiddenLayers.length >= MAX_LAYERS;
    addBtn.addEventListener('click', () => {
      if (state.hiddenLayers.length < MAX_LAYERS) { state.hiddenLayers.push(2); resetNet(); }
    });

    const remBtn = document.createElement('button');
    remBtn.className = 'nn-bracket-btn';
    remBtn.textContent = '−';
    remBtn.title = 'Remove hidden layer';
    remBtn.disabled = state.hiddenLayers.length === 0;
    remBtn.addEventListener('click', () => {
      if (state.hiddenLayers.length > 0) { state.hiddenLayers.pop(); resetNet(); }
    });

    const countSpan = document.createElement('span');
    countSpan.className = 'nn-layer-count';
    countSpan.textContent = state.hiddenLayers.length;

    const labelSpan = document.createElement('span');
    labelSpan.className = 'nn-bracket-label';
    labelSpan.textContent = state.hiddenLayers.length === 0 ? 'no hidden layers' : 'Hidden layers';

    header.append(addBtn, remBtn, countSpan, labelSpan);
    el.appendChild(header);

    const line = document.createElement('div');
    line.className = 'nn-bracket-line';
    if (state.hiddenLayers.length === 0) line.classList.add('nn-bracket-line--empty');
    el.appendChild(line);

    return el;
  }

  function positionBracket(containerRect) {
    const cont    = document.getElementById('nn-network-diagram');
    const bracket = document.getElementById('nn-bracket');
    if (!cont || !bracket) return;
    const cr = containerRect || cont.getBoundingClientRect();

    const hidden = cont.querySelectorAll('.nn-col[data-layer]');
    let left, right;
    if (hidden.length > 0) {
      left  = hidden[0].getBoundingClientRect().left - cr.left;
      right = hidden[hidden.length - 1].getBoundingClientRect().right - cr.left;
    } else {
      // No hidden layers: span the gap between the input and output columns
      const cols = cont.querySelectorAll('.nn-col');
      left  = cols[0].getBoundingClientRect().right - cr.left;
      right = cols[cols.length - 1].getBoundingClientRect().left - cr.left;
    }
    let width = right - left;
    if (width < 100) { left -= (100 - width) / 2; width = 100; }  // keep a usable minimum, centered
    bracket.style.left  = `${left}px`;
    bracket.style.width = `${width}px`;
  }

  // ── Input neuron gradient (static, rendered once) ──────────────────────
  function drawInputNeuron(canvas, featureIdx) {
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    const W = canvas.width, H = canvas.height;
    const img = ctx.createImageData(W, H);
    for (let py = 0; py < H; py++) {
      for (let px = 0; px < W; px++) {
        // blue (negative) → white (0) → orange (positive), matching the edges
        const t = featureIdx === 0 ? px / W : 1 - py / H;
        const [r, g, b] = valToRGB(t);
        const i = (py * W + px) * 4;
        img.data[i] = r; img.data[i + 1] = g; img.data[i + 2] = b;
        img.data[i + 3] = 255;
      }
    }
    ctx.putImageData(img, 0, 0);
  }

  // ── Synapse SVG ────────────────────────────────────────────────────────
  function getNeuronCenters(containerRect) {
    const all = [];

    // Input
    const inp = [];
    ['nn-input-x', 'nn-input-y'].forEach(id => {
      const el = document.getElementById(id);
      if (!el) return;
      const r = el.getBoundingClientRect();
      inp.push({ x: r.left - containerRect.left + r.width / 2, y: r.top - containerRect.top + r.height / 2, hw: r.width / 2 });
    });
    all.push(inp);

    // Hidden layers
    state.hiddenLayers.forEach((nNeurons, li) => {
      const lc = [];
      for (let ni = 0; ni < nNeurons; ni++) {
        const el = document.getElementById(`nn-neuron-${li}-${ni}`);
        if (!el) continue;
        const r = el.getBoundingClientRect();
        lc.push({ x: r.left - containerRect.left + r.width / 2, y: r.top - containerRect.top + r.height / 2, hw: r.width / 2 });
      }
      all.push(lc);
    });

    // Output
    const outEl = document.getElementById('nn-output-neuron');
    if (outEl) {
      const r = outEl.getBoundingClientRect();
      all.push([{ x: r.left - containerRect.left + r.width / 2, y: r.top - containerRect.top + r.height / 2, hw: r.width / 2 }]);
    }

    return all;
  }

  function setSynapseStyle(line, w) {
    const absW  = Math.abs(w);
    const alpha = Math.max(0.3, Math.min(0.85, absW * 0.9)).toFixed(2);
    const sw    = Math.min(3.3, 0.4 + absW * 3.5).toFixed(2);
    const color = w >= 0
      ? `rgba(224,123,57,${alpha})`
      : `rgba(58,127,193,${alpha})`;
    line.setAttribute('stroke', color);
    line.setAttribute('stroke-width', sw);
  }

  function drawSynapses() {
    const svg  = document.getElementById('nn-synapse-svg');
    const cont = document.getElementById('nn-network-diagram');
    if (!svg || !cont || !state.net) return;

    svg.innerHTML = '';
    state.synapseLines = [];

    const cr = cont.getBoundingClientRect();
    if (cr.width === 0) { requestAnimationFrame(() => drawSynapses()); return; }

    positionBracket(cr);

    svg.setAttribute('width',  cr.width);
    svg.setAttribute('height', cr.height);

    const centers = getNeuronCenters(cr);

    for (let l = 0; l < centers.length - 1; l++) {
      const from = centers[l];
      const to   = centers[l + 1];
      const W    = state.net.W[l];

      to.forEach((toC, i) => {
        from.forEach((fromC, j) => {
          const w  = W[i]?.[j] ?? 0;
          const x1 = fromC.x + fromC.hw;
          const y1 = fromC.y;
          const x2 = toC.x - toC.hw;
          const y2 = toC.y;
          const cx = (x2 - x1) * 0.45;

          const path = document.createElementNS('http://www.w3.org/2000/svg', 'path');
          path.setAttribute('d', `M ${x1} ${y1} C ${x1 + cx} ${y1} ${x2 - cx} ${y2} ${x2} ${y2}`);
          path.setAttribute('fill', 'none');
          path.setAttribute('class', 'nn-synapse-line');
          setSynapseStyle(path, w);
          svg.appendChild(path);
          state.synapseLines.push(path);
        });
      });
    }

    if (state.isRunning) {
      svg.classList.add('nn-synapse-svg--flowing');
    }
  }

  function updateSynapseWeights() {
    if (!state.net || !state.synapseLines.length) return;
    let idx = 0;
    for (let l = 0; l < state.net.W.length; l++) {
      for (let i = 0; i < state.net.W[l].length; i++) {
        for (let j = 0; j < state.net.W[l][i].length; j++) {
          const line = state.synapseLines[idx++];
          if (line) setSynapseStyle(line, state.net.W[l][i][j]);
        }
      }
    }
  }

  function setFlowing(active) {
    const svg = document.getElementById('nn-synapse-svg');
    if (!svg) return;
    svg.classList.toggle('nn-synapse-svg--flowing', active);
  }

  // ── Grid computations ──────────────────────────────────────────────────
  function computeGrid(net, res) {
    const step = (2 * DATA_RANGE) / (res - 1);
    const vals = new Float32Array(res * res);
    for (let row = 0; row < res; row++) {
      const yv = DATA_RANGE - row * step;
      for (let col = 0; col < res; col++) {
        vals[row * res + col] = net ? net.predict([-DATA_RANGE + col * step, yv]) : 0.5;
      }
    }
    return vals;
  }

  function computeNeuronGrid(net, li, ni, res) {
    const step = (2 * DATA_RANGE) / (res - 1);
    const vals = new Float32Array(res * res);
    for (let row = 0; row < res; row++) {
      const yv = DATA_RANGE - row * step;
      for (let col = 0; col < res; col++) {
        vals[row * res + col] = net ? net.neuronActivation([-DATA_RANGE + col * step, yv], li, ni) : 0;
      }
    }
    return vals;
  }

  // ── Colour mapping ─────────────────────────────────────────────────────
  function valToRGB(t) {
    // blue (0) → white (0.5) → orange (1)
    if (t < 0.5) {
      const s = t * 2;
      return [Math.round(55 + s * 200), Math.round(126 + s * 129), Math.round(184 + s * 71)];
    }
    const s = (t - 0.5) * 2;
    return [255, Math.round(255 - s * 128), Math.round(255 - s * 220)];
  }

  function renderHeatmapCanvas(canvasId, vals, res) {
    const canvas = document.getElementById(canvasId);
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    const lo  = Math.min(...vals), hi = Math.max(...vals);
    const span = hi - lo < 0.01 ? 1 : hi - lo;
    const img = ctx.createImageData(res, res);
    for (let i = 0; i < res * res; i++) {
      const [r, g, b] = valToRGB((vals[i] - lo) / span);
      img.data[i * 4]     = r;
      img.data[i * 4 + 1] = g;
      img.data[i * 4 + 2] = b;
      img.data[i * 4 + 3] = 255;
    }
    const tmp = document.createElement('canvas');
    tmp.width = tmp.height = res;
    tmp.getContext('2d').putImageData(img, 0, 0);
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(tmp, 0, 0, res, res, 0, 0, canvas.width, canvas.height);
  }

  function renderAllNeurons(net) {
    if (!net) return;
    state.hiddenLayers.forEach((nNeurons, li) => {
      for (let ni = 0; ni < nNeurons; ni++) {
        renderHeatmapCanvas(`nn-neuron-${li}-${ni}`, computeNeuronGrid(net, li, ni, NEURON_GRID), NEURON_GRID);
      }
    });
    // Output neuron: full boundary heatmap
    const outCanvas = document.getElementById('nn-output-neuron');
    if (!outCanvas || !net) return;
    const res  = NEURON_GRID;
    const vals = computeGrid(net, res);
    const img  = outCanvas.getContext('2d').createImageData(res, res);
    for (let i = 0; i < res * res; i++) {
      const [r, g, b] = valToRGB(vals[i]);
      img.data[i * 4]     = r;
      img.data[i * 4 + 1] = g;
      img.data[i * 4 + 2] = b;
      img.data[i * 4 + 3] = 255;
    }
    const tmp = document.createElement('canvas');
    tmp.width = tmp.height = res;
    tmp.getContext('2d').putImageData(img, 0, 0);
    const ctx = outCanvas.getContext('2d');
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(tmp, 0, 0, res, res, 0, 0, outCanvas.width, outCanvas.height);
  }

  // ── Boundary canvas ────────────────────────────────────────────────────
  function renderBoundary() {
    const canvas = document.getElementById('nn-boundary-canvas');
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    const CW = canvas.width, CH = canvas.height;

    ctx.clearRect(0, 0, CW, CH);

    const vals = computeGrid(state.net, GRID);
    const imgData = ctx.createImageData(GRID, GRID);
    for (let i = 0; i < GRID * GRID; i++) {
      const [r, g, b] = valToRGB(vals[i]);
      imgData.data[i * 4]     = r;
      imgData.data[i * 4 + 1] = g;
      imgData.data[i * 4 + 2] = b;
      imgData.data[i * 4 + 3] = 185;
    }
    const tmp = document.createElement('canvas');
    tmp.width = tmp.height = GRID;
    tmp.getContext('2d').putImageData(imgData, 0, 0);
    ctx.drawImage(tmp, 0, 0, GRID, GRID, 0, 0, CW, CH);

    const toX  = v => ((v + DATA_RANGE) / (2 * DATA_RANGE)) * CW;
    const toY  = v => CH - ((v + DATA_RANGE) / (2 * DATA_RANGE)) * CH;

    // Class 0 (blue) drawn as circles, class 1 (orange) as squares
    const drawPts = (xs, ys, hollow) => {
      xs.forEach((pt, i) => {
        const cx = toX(pt[0]), cy = toY(pt[1]);
        const color = ys[i] === 0 ? '#3a7fc1' : '#e07b39';
        const square = ys[i] !== 0;
        ctx.beginPath();
        if (square) ctx.rect(cx - 4, cy - 4, 8, 8);
        else        ctx.arc(cx, cy, 4, 0, 2 * Math.PI);
        if (hollow) {
          ctx.strokeStyle = color;
          ctx.lineWidth   = 1.5;
          ctx.stroke();
        } else {
          ctx.fillStyle   = color;
          ctx.fill();
          ctx.strokeStyle = '#fff';
          ctx.lineWidth   = 0.8;
          ctx.stroke();
        }
      });
    };

    drawPts(state.trainX, state.trainY, false);
    if (state.showTest) drawPts(state.testX, state.testY, true);
  }

  // ── Loss chart ─────────────────────────────────────────────────────────
  function renderLossChart() {
    const ep = state.trainLosses.map((_, i) => i);
    const traces = [
      { x: ep, y: state.trainLosses, mode: 'lines', name: 'Train', line: { color: '#3a7fc1', width: 2 } },
      { x: ep, y: state.testLosses,  mode: 'lines', name: 'Test',  line: { color: '#e07b39', width: 2, dash: 'dash' } },
    ];
    const layout = {
      margin: { l: 48, r: 12, t: 16, b: 40 },
      height: 160,
      xaxis: { title: 'Epoch', tickfont: { size: 10 } },
      yaxis: { title: 'Loss',  tickfont: { size: 10 } },
      legend: { orientation: 'h', x: 0, y: 1.18, font: { size: 10 } },
      paper_bgcolor: '#fff', plot_bgcolor: '#fff',
    };
    if (!state.lossReady) {
      Plotly.newPlot('nn-loss-chart', traces, layout, PLOTLY_CFG);
      state.lossReady = true;
    } else {
      Plotly.react('nn-loss-chart', traces, layout);
    }
  }

  // ── Training ───────────────────────────────────────────────────────────
  function runOneEpoch() {
    const { net, trainX, trainY, batchSize, lr } = state;
    if (!net) return;
    const n = trainX.length;
    const order = Array.from({ length: n }, (_, i) => i);
    for (let i = n - 1; i > 0; i--) {
      const j = Math.floor(Math.random() * (i + 1));
      [order[i], order[j]] = [order[j], order[i]];
    }
    for (let s = 0; s < n; s += batchSize) {
      const bi = order.slice(s, s + batchSize);
      net.trainBatch(bi.map(i => trainX[i]), bi.map(i => trainY[i]), lr);
    }
    state.epoch++;
    state.trainLosses.push(net.binaryLoss(trainX, trainY));
    state.testLosses.push(net.binaryLoss(state.testX, state.testY));
  }

  function doStep() {
    runOneEpoch();
    renderBoundary();
    renderAllNeurons(state.net);
    renderLossChart();
    updateSynapseWeights();
    updateStats();
  }

  function startRunning() {
    if (state.isRunning) return;
    state.isRunning = true;
    document.getElementById('nn-run-btn').innerHTML = '&#9632; Pause';
    setFlowing(true);
    scheduleNext();
  }

  function stopRunning() {
    state.isRunning = false;
    clearTimeout(state.animTimer);
    state.animTimer = null;
    const btn = document.getElementById('nn-run-btn');
    if (btn) btn.innerHTML = '&#9654; Run';
    setFlowing(false);
  }

  function scheduleNext() {
    if (!state.isRunning) return;
    doStep();
    state.animTimer = setTimeout(scheduleNext, ANIM_MS);
  }

  function updateStats() {
    const tl  = state.trainLosses;
    const tel = state.testLosses;
    document.getElementById('nn-epoch-val').textContent      = state.epoch;
    document.getElementById('nn-train-loss-val').textContent = tl.length  ? tl[tl.length - 1].toFixed(4) : '—';
    document.getElementById('nn-test-loss-val').textContent  = tel.length ? tel[tel.length - 1].toFixed(4) : '—';
  }

  // ── Rebuild / reset ────────────────────────────────────────────────────
  async function loadDataset() {
    const raw = await fetchDataset(state.dataset, 200);
    const { trainX, trainY, testX, testY } = splitData(raw, state.splitRatio);
    Object.assign(state, { trainX, trainY, testX, testY });
  }

  function resetNet() {
    stopRunning();
    state.net         = new MLP(state.hiddenLayers, state.activation);
    state.epoch       = 0;
    state.trainLosses = [];
    state.testLosses  = [];
    state.lossReady   = false;

    buildDiagram();
    renderBoundary();
    renderAllNeurons(state.net);
    renderLossChart();
    updateStats();
  }

  async function fullReset() {
    stopRunning();
    await loadDataset();
    state.hiddenLayers = [2];
    state.activation   = 'relu';
    document.getElementById('nn-activation-select').value = 'relu';
    resetNet();
  }

  // ── DOM wiring ─────────────────────────────────────────────────────────
  function wireControls() {
    // Dataset buttons + previews
    document.querySelectorAll('.nn-dataset-btn').forEach(btn => {
      btn.addEventListener('click', () => {
        document.querySelectorAll('.nn-dataset-btn').forEach(b => b.classList.remove('nn-dataset-btn--active'));
        document.querySelectorAll('.nn-dataset-item').forEach(item => item.classList.remove('nn-dataset-item--active'));
        btn.classList.add('nn-dataset-btn--active');
        btn.closest('.nn-dataset-item').classList.add('nn-dataset-item--active');
        state.dataset = btn.dataset.dataset;
        loadDataset().then(() => resetNet());
      });
    });

    // Clicking the preview canvas also selects the dataset
    document.querySelectorAll('.nn-dataset-preview').forEach(canvas => {
      canvas.addEventListener('click', () => {
        canvas.previousElementSibling?.click();
      });
    });

    // Train/test split
    const splitSlider = document.getElementById('nn-split-slider');
    splitSlider.addEventListener('input', () => {
      state.splitRatio = parseInt(splitSlider.value) / 100;
      document.getElementById('nn-split-val').textContent = splitSlider.value;
      loadDataset().then(() => resetNet());
    });

    // Show test points
    document.getElementById('nn-show-test').addEventListener('change', e => {
      state.showTest = e.target.checked;
      renderBoundary();
    });

    // Activation function
    document.getElementById('nn-activation-select').addEventListener('change', e => {
      state.activation = e.target.value;
      resetNet();
    });

    // Learning rate
    const lrSlider = document.getElementById('nn-lr-slider');
    lrSlider.addEventListener('input', () => {
      state.lr = LR_VALUES[parseInt(lrSlider.value)];
      document.getElementById('nn-lr-val').textContent = state.lr;
    });

    // Batch size
    const bsSlider = document.getElementById('nn-bs-slider');
    bsSlider.addEventListener('input', () => {
      state.batchSize = BS_VALUES[parseInt(bsSlider.value)];
      document.getElementById('nn-bs-val').textContent = state.batchSize;
    });

    // Run / Step / Reset
    document.getElementById('nn-run-btn').addEventListener('click', () => {
      if (state.isRunning) stopRunning(); else startRunning();
    });
    document.getElementById('nn-reset-btn').addEventListener('click', resetNet);
  }

  // ── Bootstrap ──────────────────────────────────────────────────────────
  let bootstrapped = false;

  function bootstrap() {
    if (bootstrapped) return;
    bootstrapped = true;

    wireControls();
    initPreviews();
    fullReset();

    // Redraw synapses when the diagram is resized (e.g. sidebar toggle)
    const diagEl = document.getElementById('nn-network-diagram');
    if (diagEl && window.ResizeObserver) {
      new ResizeObserver(() => requestAnimationFrame(() => drawSynapses())).observe(diagEl);
    }
  }

  registerDemo('neural_network', { bootstrap });
})();
