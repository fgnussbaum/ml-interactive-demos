(() => {
  // The pure game logic lives in classification_game.engine.js (window.CG),
  // lazy-loaded on first activation so other demos don't pay for it. All the
  // old /api/classification_game/* calls are now synchronous CG.* calls.
  function _loadScript(src) {
    return new Promise((resolve, reject) => {
      const s = document.createElement('script');
      s.src = src; s.onload = resolve; s.onerror = reject;
      document.head.appendChild(s);
    });
  }
  let _engineReady = null;
  function _ensureEngine() {
    if (!_engineReady) _engineReady = (async () => {
      if (!window.CG) await _loadScript('js/demos/classification_game.engine.js');
      window.CG.load(await getJSON('data/classification_game.json'));
    })();
    return _engineReady;
  }

  // ── State ──────────────────────────────────────────────────────────────────

  const state = {
    config: null,          // from GET /config — static game graph
    datasets: null,        // from GET /datasets — picker metadata + derived stats
    dataset: null,         // selected dataset id
    gameState: null,       // latest GameState JSON from server
    availableTrains: [],   // model IDs that can be trained right now
    trapTrains: [],        // model IDs offered as deliberate wrong choices
    availableExplores: [], // entry actions: [{ target, label }] at the current node
    trapHits: 0,           // count of wrong choices made — the ship-time score
    log: [],               // { model_id, model_label, threshold, k, accuracy, macro_f1, real_cost }
    sweepRows: null,       // from POST /sweep — 50-point curve for current model
    kcurveRows: null,      // from POST /kcurve — k validation curve for KNN
    costFn: 10,
    costFp: 1,
    showCost: true,        // false for datasets without cost framing (seeds)
  };

  // Fallback role colors (used only if a class has no explicit color from the API).
  const ROLE_COLOR = { safe: '#4a9eff', event: '#e45756' };

  // ── DOM refs ───────────────────────────────────────────────────────────────

  const el = id => document.getElementById(id);

  const elSetup           = el('mp-setup');
  const elGame            = el('mp-game');
  const elDatasetGrid     = el('mp-dataset-grid');
  const elEdaPanel        = el('mp-eda-panel');
  const elEdaTitle        = el('mp-eda-title');
  const elEdaNote         = el('mp-eda-note');
  const elGameCallout     = el('mp-game-callout');
  const elStageOverlay    = el('mp-stage-overlay');
  const elStageTitle      = el('mp-stage-title');
  const elStageText       = el('mp-stage-text');
  const elStageLetsGo     = el('mp-stage-letsgo');
  const elRevealRow       = el('mp-reveal-row');
  const elRevealGameBtn   = el('mp-reveal-game-btn');
  const elGamePanels      = el('mp-game-panels');
  const elSetupDetail     = el('mp-setup-detail');
  const elIntroText       = el('mp-intro-text');
  const elPreviewStats    = el('mp-preview-stats');
  const elCostFn          = el('mp-cost-fn');
  const elCostFnVal       = el('mp-cost-fn-val');
  const elCostFnLabel     = el('mp-cost-fn-label');
  const elCostFp          = el('mp-cost-fp');
  const elCostFpVal       = el('mp-cost-fp-val');
  const elCostFpLabel     = el('mp-cost-fp-label');
  const elInfoScenario    = el('mp-info-scenario');
  const elInfoFn          = el('mp-info-fn');
  const elInfoFp          = el('mp-info-fp');
  const elInfoFnLabel     = el('mp-info-fn-label');
  const elInfoFpLabel     = el('mp-info-fp-label');
  const elNodeDesc        = el('mp-node-desc');
  const elTrainButtons    = el('mp-train-buttons');
  const elExploreButtons  = el('mp-explore-buttons');
  const elTrap            = el('mp-trap');
  const elQuip            = el('mp-quip');
  const elSpotlightEmpty  = el('mp-spotlight-empty');
  const elSpotlightContent = el('mp-spotlight-content');
  const elModelName       = el('mp-model-name');
  const elBarAcc          = el('mp-bar-acc');
  const elBarF1           = el('mp-bar-f1');
  const elBarCost         = el('mp-bar-cost');
  const elValAcc          = el('mp-val-acc');
  const elValF1           = el('mp-val-f1');
  const elValCost         = el('mp-val-cost');
  const elSweepSection    = el('mp-sweep-section');   // results pane: sweep curve
  const elTuneSubpanel    = el('mp-tune-subpanel');   // action pane: slider + commit
  const elSweepChart      = el('mp-sweep-chart');
  const elThresholdSlider = el('mp-threshold-slider');
  const elThresholdVal    = el('mp-threshold-val');
  const elThrAcc          = el('mp-thr-acc');
  const elThrF1           = el('mp-thr-f1');
  const elThrCost         = el('mp-thr-cost');
  const elCommitBtn       = el('mp-commit-btn');
  const elKtuneSubpanel   = el('mp-ktune-subpanel');   // action pane: k slider + commit
  const elKcurveSection   = el('mp-kcurve-section');   // results pane: k validation curve
  const elKcurveChart     = el('mp-kcurve-chart');
  const elKSlider         = el('mp-k-slider');
  const elKVal            = el('mp-k-val');
  const elKAcc            = el('mp-k-acc');
  const elKF1             = el('mp-k-f1');
  const elKCost           = el('mp-k-cost');
  const elKCommitBtn      = el('mp-k-commit-btn');
  const elLogEmpty        = el('mp-log-empty');
  const elLogTable        = el('mp-log-table');
  const elLogTbody        = el('mp-log-tbody');
  const elSpotlightPanel  = el('mp-spotlight-panel');
  const elShipResult      = el('mp-ship-result');
  const elShipContent     = el('mp-ship-content');

  // ── Setup screen: dataset picker ─────────────────────────────────────────────

  // Renders YAML-authored text as HTML so <em>, <strong>, <br> work in YAML fields.
  // All content is repo-controlled YAML — never user input.
  function _setRichText(el, html) { el.innerHTML = html ?? ''; }

  const _curDataset = () => state.datasets?.find(d => d.id === state.dataset) ?? null;

  async function _fetchDatasets() {
    if (state.datasets) return;
    await _ensureEngine();
    state.datasets = CG.datasets();
  }

  // One small two-segment (or N-segment) sparkbar of class proportions, colored
  // by cost role. Used both in the cards and reused conceptually by the plot.
  function _sparkHTML(classes) {
    const segs = classes.map(c => {
      const color = c.color ?? ROLE_COLOR[c.role] ?? '#aec6e8';
      return `<span class="mp-spark-seg" style="width:${(c.prop * 100).toFixed(1)}%;background:${color}"
               title="${c.name}: ${(c.prop * 100).toFixed(1)}%"></span>`;
    }).join('');
    return `<span class="mp-spark">${segs}</span>`;
  }

  function _renderDatasetCards() {
    elDatasetGrid.innerHTML = '';
    (state.datasets ?? []).forEach(ds => {
      const btn = document.createElement('button');
      btn.className       = 'mp-dataset-card';
      btn.dataset.dataset = ds.id;
      btn.innerHTML = `
        <span class="mp-card-title">${ds.title}</span>
        <span class="mp-card-stats">${_fmtCount(ds.n_samples)} ${ds.unit_noun}s &middot; ${ds.n_features} features</span>
        <span class="mp-card-blurb">${ds.blurb}</span>
        ${_sparkHTML(ds.classes)}
      `;
      elDatasetGrid.appendChild(btn);
    });
  }

  elDatasetGrid.addEventListener('mouseover', e => {
    const card = e.target.closest('.mp-dataset-card');
    if (card && card.dataset.dataset !== state.dataset) _selectDataset(card.dataset.dataset);
  });

  elDatasetGrid.addEventListener('click', e => {
    const card = e.target.closest('.mp-dataset-card');
    if (!card) return;
    if (card.dataset.dataset !== state.dataset) _selectDataset(card.dataset.dataset);
    _startGame();
  });

  // Compact sample counts: 7200 -> "7.2k".
  function _fmtCount(n) {
    return n >= 1000 ? `${(n / 1000).toFixed(1)}k` : String(n);
  }

  function _selectDataset(id) {
    const ds = state.datasets?.find(d => d.id === id);
    if (!ds) return;
    state.dataset = id;

    elDatasetGrid.querySelectorAll('.mp-dataset-card').forEach(c =>
      c.classList.toggle('active', c.dataset.dataset === id));

    // Intro text + cost-slider labels + defaults all come from the dataset YAML.
    _setRichText(elIntroText, ds.intro);

    elCostFnLabel.textContent = ds.cost_labels.fn ?? 'Missing an event costs';
    elCostFpLabel.textContent = ds.cost_labels.fp ?? 'A false alarm costs';

    const dFn = ds.cost_defaults.fn ?? 10;
    const dFp = ds.cost_defaults.fp ?? 1;
    state.costFn = dFn; elCostFn.value = dFn; elCostFnVal.textContent = dFn;
    state.costFp = dFp; elCostFp.value = dFp; elCostFpVal.textContent = dFp;

    state.showCost = ds.show_cost ?? true;

    elSetupDetail.classList.remove('hidden');
    _applyCostVisibility();
    // Defer the preview render so the browser has laid out the newly-visible
    // panel before Plotly measures the container width.
    requestAnimationFrame(() => { _renderPreview(); });
  }

  function _applyCostVisibility() {
    const show = state.showCost;
    el('mp-cost-fn-row').classList.toggle('hidden', !show);
    el('mp-cost-fp-row').classList.toggle('hidden', !show);
    el('mp-info-cost-group').classList.toggle('hidden', !show);
    el('mp-cost-metric-row').classList.toggle('hidden', !show);
    const thCost = el('mp-log-th-cost');
    if (thCost) thCost.classList.toggle('hidden', !show);
  }

  // Preview = derived stats line + class-distribution bar for the current pick.
  function _renderPreview() {
    const ds = _curDataset();
    if (!ds) return;

    const rows = ds.classes.map(c =>
      `${c.name} <strong>${(c.prop * 100).toFixed(1)}%</strong>` +
      (c.role === 'event' ? ' <em>(event)</em>' : '')
    ).join(' &middot; ');
    elPreviewStats.innerHTML = `
      <div><strong>${_fmtCount(ds.n_samples)}</strong> ${ds.unit_noun}s &middot;
           <strong>${ds.n_features}</strong> features &middot;
           <strong>${ds.classes.length}</strong> classes</div>
      <div>${rows}</div>
      <div class="mp-preview-cite">${ds.citation}</div>
    `;
  }

  // ── EDA panel ─────────────────────────────────────────────────────────────

  const _EDA_CHART_H = 260;   // shared Plotly height for all three EDA charts
  const _EDA_MARGIN  = { t: 10, b: 44, l: 12, r: 12 };

  let _edaData              = null;   // current dataset's EDA payload
  let _edaSelFeat           = null;   // feature selected via chart2 click (null = default top-3 view)
  let _edaChart2Listening   = false;  // guard: attach plotly_click listener only once
  let _edaHintDismissed     = false;  // hint disappears permanently after first feature click
  let _edaFeatureInspected  = false;  // true once user selects any feature; resets with game

  async function _fetchAndRenderEda(datasetId) {
    try {
      await _ensureEngine();
      const data = CG.eda(datasetId);
      if (!data) return;
      _edaData    = data;
      _edaSelFeat = null;
      _renderEdaChart1(data, datasetId);
      _renderEdaChart2(data);
      _renderEdaChart3(data);
      _renderEdaLegend(data);
      // Resize after layout settles — chart divs may have been hidden until now.
      requestAnimationFrame(() => {
        ['mp-eda-chart1', 'mp-eda-chart2', 'mp-eda-chart3'].forEach(id => {
          try { Plotly.Plots.resize(id); } catch (_) {}
        });
      });
    } catch (err) { console.error('EDA fetch failed', err); }
  }

  function _edaChart2Click(evt) {
    const feat = evt.points[0]?.y;
    if (!feat || !_edaData) return;
    _edaSelFeat = (_edaSelFeat === feat) ? null : feat;  // toggle
    if (!_edaHintDismissed) {
      _edaHintDismissed = true;
      const hint = document.getElementById('mp-eda-hint2');
      if (hint) hint.textContent = '';
    }
    if (_edaSelFeat && !_edaFeatureInspected) {
      _edaFeatureInspected = true;
      if (state.gameState) state.gameState.eda_feature_inspected = true;
    }
    _renderEdaChart2(_edaData);
    _renderEdaChart3(_edaData);
  }

  // Chart 1: wine = vertical bar histogram with threshold line;
  //          scatter type = 2D scatter colored by class;
  //          default = horizontal bar of class proportions (thyroid).
  function _renderEdaChart1(data, datasetId) {
    el('mp-eda-title1').textContent = data.chart1_title;

    if (data.chart1_type === 'scatter') {
      const clsColor = data.class_colors ?? {};
      const traces = (data.chart1_scatter ?? []).map(s => ({
        type: 'scatter', mode: 'markers', name: s.name,
        x: s.x, y: s.y,
        marker: { color: clsColor[s.name] ?? '#999', size: 5, opacity: 0.75 },
        hovertemplate: `${s.name}<br>${data.chart1_xlabel}: %{x:.3f}<br>${data.chart1_ylabel}: %{y:.3f}<extra></extra>`,
      }));
      Plotly.react('mp-eda-chart1', traces, {
        margin: { t: 10, b: 44, l: 50, r: 12 },
        height: _EDA_CHART_H,
        xaxis: { title: data.chart1_xlabel, automargin: true },
        yaxis: { title: data.chart1_ylabel, automargin: true },
        legend: { orientation: 'h', x: 0, y: -0.32, font: { size: 10 } },
      }, PLOTLY_CFG);
      return;
    }

    const items  = data.chart1_items;
    const colors = data.chart1_colors;

    if (datasetId === 'wine') {
      // Vertical bar: x = quality score label, y = count
      const shapes = data.chart1_threshold != null ? [{
        type: 'line', xref: 'x', yref: 'paper',
        x0: data.chart1_threshold, x1: data.chart1_threshold, y0: 0, y1: 1,
        line: { color: '#e45756', dash: 'dot', width: 2 },
      }] : [];
      Plotly.react('mp-eda-chart1', [{
        type: 'bar',
        x: items.map(d => d.label),
        y: items.map(d => d.value),
        marker: { color: colors },
        hovertemplate: 'Quality %{x}: %{y} wines<extra></extra>',
      }], {
        margin: { t: 10, b: 36, l: 44, r: 12 },
        height: _EDA_CHART_H,
        xaxis: { title: data.chart1_xlabel, automargin: true },
        yaxis: { title: 'Count', automargin: true },
        shapes,
        annotations: data.chart1_threshold != null ? [{
          x: data.chart1_threshold, xref: 'x', y: 1, yref: 'paper',
          xanchor: 'left', yanchor: 'top', xshift: 4,
          text: 'premium threshold', showarrow: false,
          font: { size: 10, color: '#e45756' },
        }] : [],
      }, PLOTLY_CFG);

    } else {
      // Horizontal bar: x = proportion, y = class name
      Plotly.react('mp-eda-chart1', [{
        type: 'bar', orientation: 'h',
        x: items.map(d => d.value * 100),
        y: items.map(d => d.label),
        marker: { color: colors },
        text: items.map(d => `${(d.value * 100).toFixed(1)}%`),
        textposition: 'auto',
        hovertemplate: '%{y}: %{x:.1f}%<extra></extra>',
      }], {
        margin: { t: 10, b: 36, l: 64, r: 12 },
        height: _EDA_CHART_H,
        xaxis: { title: data.chart1_xlabel, ticksuffix: '%', range: [0, 100], automargin: true },
        yaxis: { automargin: true },
      }, PLOTLY_CFG);
    }
  }

  // Chart 2: horizontal bar ranking (feature correlations or separability scores).
  // Clicking a bar selects that feature; chart3 updates to show its strip+box.
  function _renderEdaChart2(data) {
    el('mp-eda-title2').textContent = data.chart2_title;
    const items    = data.chart2_items;
    const reversed = [...items].reverse();

    // When a feature is selected, highlight it and mute the rest.
    const rColors = _edaSelFeat
      ? reversed.map(d => d.label === _edaSelFeat ? '#00662c' : '#ccc')
      : [...data.chart2_colors].reverse();

    const shapes = data.chart2_refline != null ? [{
      type: 'line', xref: 'x', yref: 'paper',
      x0: data.chart2_refline, x1: data.chart2_refline, y0: 0, y1: 1,
      line: { color: '#999', dash: 'dot', width: 1.5 },
    }] : [];

    Plotly.react('mp-eda-chart2', [{
      type: 'bar', orientation: 'h',
      x: reversed.map(d => d.value),
      y: reversed.map(d => d.label),
      marker: { color: rColors },
      hovertemplate: '%{y}: %{x:.3f}<extra></extra>',
    }], {
      margin: { t: 10, b: 36, l: 44, r: 12 },
      height: _EDA_CHART_H,
      xaxis: { title: data.chart2_xlabel, automargin: true },
      yaxis: { automargin: true, tickfont: { size: 10 } },
      shapes,
      cursor: 'pointer',
    }, PLOTLY_CFG);

    if (!_edaChart2Listening) {
      document.getElementById('mp-eda-chart2').on('plotly_click', _edaChart2Click);
      _edaChart2Listening = true;
    }

    const hint = document.getElementById('mp-eda-hint2');
    if (hint && !_edaHintDismissed) hint.textContent = 'Click a bar to explore its distribution';
  }

  // Chart 3: two modes.
  // Default: grouped box plots for chart3_default features (precomputed stats, no strip).
  // Single-feature: box + jittered strip for the selected feature (raw points).
  function _renderEdaChart3(data) {
    const plots    = data.chart3_plots;   // all features, [{feature, classes:[{name,…,points}]}]
    const clsColor = data.class_colors ?? {};
    if (!plots.length) return;

    const classNames = [];
    plots[0].classes.forEach(c => { if (!classNames.includes(c.name)) classNames.push(c.name); });

    if (_edaSelFeat) {
      const plot     = plots.find(p => p.feature === _edaSelFeat);
      const featLabel = (data.feature_legend ?? {})[_edaSelFeat] ?? _edaSelFeat;
      if (!plot) return;

      if (plot.is_binary) {
        // Binary feature: stacked horizontal bar showing 0/1 split per class.
        el('mp-eda-title3').textContent = `${featLabel}: 0 / 1 split by class`;
        const traces = [
          {
            type: 'bar', orientation: 'h', name: `${featLabel} = 0`,
            x: classNames.map(cls => (1 - plot.classes.find(c => c.name === cls).mean) * 100),
            y: classNames,
            marker: { color: '#ddd', line: { color: '#bbb', width: 1 } },
            hovertemplate: `%{y}: %{x:.1f}% have ${featLabel}=0<extra></extra>`,
          },
          {
            type: 'bar', orientation: 'h', name: `${featLabel} = 1`,
            x: classNames.map(cls => plot.classes.find(c => c.name === cls).mean * 100),
            y: classNames,
            marker: { color: '#555' },
            hovertemplate: `%{y}: %{x:.1f}% have ${featLabel}=1<extra></extra>`,
          },
        ];
        Plotly.react('mp-eda-chart3', traces, {
          margin: { t: 10, b: 56, l: 70, r: 12 },
          height: _EDA_CHART_H,
          barmode: 'stack',
          xaxis: { title: '% of class', range: [0, 100], ticksuffix: '%', automargin: true },
          yaxis: { automargin: true },
          legend: { orientation: 'h', x: 0, y: -0.32, font: { size: 11 } },
        }, PLOTLY_CFG);

      } else {
        // Continuous feature: box + jittered strip using raw subsampled points.
        el('mp-eda-title3').textContent = `${featLabel} — distribution by class`;
        const traces = classNames.map(cls => {
          const stats = plot.classes.find(c => c.name === cls);
          const color = clsColor[cls] ?? '#999';
          return {
            type: 'box', name: cls,
            y: stats.points,
            x: Array(stats.points.length).fill(cls),
            boxpoints: 'all', jitter: 0.35, pointpos: 0,
            marker: { color, size: 3, opacity: 0.45 },
            line:   { color },
            hovertemplate: `${cls}: %{y:.3f}<extra></extra>`,
          };
        });
        Plotly.react('mp-eda-chart3', traces, {
          margin: { t: 10, b: 36, l: 44, r: 12 },
          height: _EDA_CHART_H,
          boxmode: 'group',
          legend: { orientation: 'h', x: 0, y: -0.22, font: { size: 11 } },
          xaxis: { automargin: true },
          yaxis: { automargin: true },
        }, PLOTLY_CFG);
      }

    } else {
      // No feature selected: placeholder until user clicks a bar in chart 2.
      el('mp-eda-title3').textContent = '';
      Plotly.react('mp-eda-chart3', [], {
        height: _EDA_CHART_H,
        margin: { t: 10, b: 10, l: 10, r: 10 },
        annotations: [{ text: 'Select a feature', xref: 'paper', yref: 'paper',
          x: 0.5, y: 0.5, showarrow: false, font: { size: 13, color: '#ccc' } }],
        xaxis: { visible: false },
        yaxis: { visible: false },
      }, PLOTLY_CFG);
    }
  }

  // Feature legend: shown below the EDA charts when the dataset has abbreviated names.
  function _renderEdaLegend(data) {
    const el_leg = el('mp-eda-legend');
    if (!el_leg) return;
    if (data.feature_legend && Object.keys(data.feature_legend).length > 0) {
      el_leg.innerHTML = Object.entries(data.feature_legend)
        .map(([k, v]) => `<strong>${k}</strong>&thinsp;=&thinsp;${v}`)
        .join(' &nbsp;&middot;&nbsp; ');
      el_leg.classList.remove('hidden');
    } else {
      el_leg.classList.add('hidden');
    }
  }

  function _revealGamePanels() {
    elEdaPanel.classList.add('hidden');
    elGamePanels.classList.remove('hidden');
    elGamePanels.scrollIntoView({ behavior: 'smooth', block: 'start' });
  }

  function _showStageOverlay(text, title, stage) {
    _setRichText(elStageTitle, title);
    _setRichText(elStageText, text);
    elStageOverlay.dataset.stage = stage;
    elStageOverlay.classList.remove('hidden');
  }

  function _hideStageOverlay() {
    elStageOverlay.classList.add('hidden');
  }

  elRevealGameBtn.addEventListener('click', () => {
    elRevealRow.classList.add('hidden');
    _revealGamePanels();
    const ds = _curDataset();
    if (ds?.game_callout) {
      _showStageOverlay(ds.game_callout, ds.game_callout_title, 'stage2');
    }
  });

  elStageLetsGo.addEventListener('click', () => {
    _hideStageOverlay();
  });

  // ── Setup screen: cost sliders + start ───────────────────────────────────────

  elCostFn.addEventListener('input', () => {
    state.costFn = Number(elCostFn.value);
    elCostFnVal.textContent = elCostFn.value;
  });

  elCostFp.addEventListener('input', () => {
    state.costFp = Number(elCostFp.value);
    elCostFpVal.textContent = elCostFp.value;
  });

  // ── Config fetch (cached per page load) ───────────────────────────────────

  async function _fetchConfig() {
    if (state.config) return;
    await _ensureEngine();
    state.config = CG.config();
  }

  // ── Start game ─────────────────────────────────────────────────────────────

  async function _startGame() {
    if (!state.dataset) return;
    try {
      await _fetchConfig();

      const data = CG.init(state.dataset, state.costFn, state.costFp);

      state.gameState      = data.new_state;
      if (_edaFeatureInspected) state.gameState.eda_feature_inspected = true;
      state.availableTrains = data.available_trains;
      state.trapTrains     = data.trap_trains ?? [];
      state.availableExplores = data.available_explores ?? [];
      state.trapHits       = 0;
      state.log            = [];
      state.sweepRows      = null;
      state.kcurveRows     = null;

      _showGameScreen();
      _renderNodeDesc();
      _renderTrainButtons();
      _renderExploreButtons();
    } catch (err) {
      console.error(err);
    }
  }

  function _showGameScreen() {
    elSetup.classList.add('hidden');
    elGame.classList.remove('hidden');

    const ds = _curDataset();

    elGamePanels.classList.add('hidden');
    elRevealRow.classList.remove('hidden');
    elRevealGameBtn.disabled = false;

    if (ds) {
      elEdaTitle.textContent = `Dataset Overview — ${ds.title}`;
      if (ds.eda_note) {
        _setRichText(elEdaNote, ds.eda_note);
        elEdaNote.classList.remove('hidden');
      } else {
        elEdaNote.classList.add('hidden');
      }
      _fetchAndRenderEda(ds.id);
      if (ds.eda_callout) _showStageOverlay(ds.eda_callout, ds.eda_callout_title, 'stage1');
    }
    if (ds?.game_note) {
      _setRichText(elGameCallout, ds.game_note);
      elGameCallout.classList.remove('hidden');
    } else {
      elGameCallout.classList.add('hidden');
    }
    elInfoScenario.textContent = ds ? ds.title : state.dataset;
    elInfoFnLabel.textContent  = ds?.cost_labels?.fn_short ?? 'Miss event';
    elInfoFpLabel.textContent  = ds?.cost_labels?.fp_short ?? 'False alarm';
    elInfoFn.textContent = `$${state.costFn}`;
    elInfoFp.textContent = `$${state.costFp}`;
    _applyCostVisibility();

  }

  // ── Node description ───────────────────────────────────────────────────────

  function _renderNodeDesc() {
    const nodeId  = state.gameState?.node_id ?? 'start';
    const ds      = _curDataset();
    const dsDesc  = ds?.node_descriptions?.[nodeId];
    const cfgDesc = state.config?.nodes?.[nodeId]?.description ?? '';
    _setRichText(elNodeDesc, dsDesc ?? cfgDesc);
  }

  // ── Train buttons ──────────────────────────────────────────────────────────

  function _renderTrainButtons() {
    elTrainButtons.innerHTML = '';

    // Valid choices and deliberate trap choices are rendered identically and
    // interleaved in model-ladder order, so picking the right one is a real
    // decision. The server decides on click whether a model advances or traps.
    const order = Object.keys(state.config?.models ?? {});
    const ids   = [...state.availableTrains, ...state.trapTrains];
    ids.sort((a, b) => order.indexOf(a) - order.indexOf(b));

    ids.forEach(modelId => {
      const info  = state.config?.models?.[modelId];
      const label = info ? info.label : modelId;
      const btn   = document.createElement('button');
      btn.className       = 'mp-train-btn';
      btn.dataset.modelId = modelId;
      btn.textContent     = label;
      if (info?.tooltip) btn.title = info.tooltip;
      elTrainButtons.appendChild(btn);
    });
  }

  // Click delegation — wired by Session 3's _trainModel
  elTrainButtons.addEventListener('click', e => {
    const btn = e.target.closest('.mp-train-btn');
    if (!btn || btn.disabled) return;
    _trainModel(btn.dataset.modelId);
  });

  // ── Explore (entry) buttons ─────────────────────────────────────────────────

  // Entry actions navigate into a branch (e.g. "Explore other model types")
  // without training. Rendered distinctly from train buttons so the player reads
  // them as a change of direction, not another model.
  function _renderExploreButtons() {
    elExploreButtons.innerHTML = '';
    (state.availableExplores ?? []).forEach(entry => {
      const btn = document.createElement('button');
      btn.className      = 'mp-explore-btn';
      btn.dataset.target = entry.target;
      btn.textContent    = entry.label;
      elExploreButtons.appendChild(btn);
    });
  }

  elExploreButtons.addEventListener('click', e => {
    const btn = e.target.closest('.mp-explore-btn');
    if (!btn || btn.disabled) return;
    _explore(btn.dataset.target);
  });

  async function _explore(target) {
    _hideTrap();
    _hideQuip();
    const data = CG.action(state.gameState, { type: 'explore', target });

    if (data.trap) {
      state.trapHits += 1;
      _showTrap(data.trap.message);
      return;
    }

    state.gameState        = data.new_state;
    state.availableTrains  = data.available_trains;
    state.trapTrains       = data.trap_trains ?? [];
    state.availableExplores = data.available_explores ?? [];

    _renderNodeDesc();
    _renderTrainButtons();
    _renderExploreButtons();
  }

  // ── Train action ───────────────────────────────────────────────────────────

  async function _trainModel(modelId) {
    _setTrainLoading(true, modelId);
    _hideTrap();
    _hideQuip();

    const data = CG.action(state.gameState, { type: 'train', model_id: modelId });
    _setTrainLoading(false, modelId);

    if (data.trap) {
      state.trapHits += 1;
      _showTrap(data.trap.message);
      return;
    }

    state.gameState        = data.new_state;
    state.availableTrains  = data.available_trains;
    state.trapTrains       = data.trap_trains ?? [];
    state.availableExplores = data.available_explores ?? [];

    _renderNodeDesc();
    _renderTrainButtons();
    _renderExploreButtons();
    _showQuip(data.quip ?? '');

    if (data.result) {
      _updateSpotlight(data.result);
      _appendLogRow({
        model_id:    modelId,
        model_label: data.result.label,
        threshold:   _isTunable(modelId) ? 0.5 : null,
        k:           _isKTunable(modelId) ? state.gameState.knn_k : null,
        accuracy:    data.result.accuracy,
        macro_f1:    data.result.macro_f1,
        real_cost:   data.result.real_cost,
      });
      if (_isKTunable(modelId)) {
        await _fetchKCurve(modelId);
      } else if (_isTunable(modelId)) {
        await _fetchSweep(modelId);
      } else {
        _hideTuners();
        state.sweepRows = null;
        state.kcurveRows = null;
      }
    }
  }

  // Threshold controls live in the action pane (slider + commit) while the
  // sweep curve lives in the results pane; both appear/disappear together.
  // Threshold and k tuners are mutually exclusive — showing one hides the other.
  function _showThresholdUI(show) {
    elSweepSection.classList.toggle('hidden', !show);
    elTuneSubpanel.classList.toggle('hidden', !show);
    if (show) { elKcurveSection.classList.add('hidden'); elKtuneSubpanel.classList.add('hidden'); }
  }

  function _showKtuneUI(show) {
    elKcurveSection.classList.toggle('hidden', !show);
    elKtuneSubpanel.classList.toggle('hidden', !show);
    if (show) { elSweepSection.classList.add('hidden'); elTuneSubpanel.classList.add('hidden'); }
  }

  function _hideTuners() {
    _showThresholdUI(false);
    _showKtuneUI(false);
  }

  // KNN's tuning lever is k (the validation curve), not the decision threshold.
  // Valid in every scenario (the curve uses macro-F1 / business cost).
  function _isKTunable(modelId) {
    return modelId === 'knn';
  }

  // Threshold tuning is a binary-only lever: it thresholds the single
  // abnormal-class probability, which is undefined for 3+ class datasets
  // (the server-side sweep returns no rows there). Gate the slider/sweep UI on
  // both the model being tunable AND the dataset being binary (2 classes).
  function _isTunable(modelId) {
    return !!state.config?.models?.[modelId]?.tunable_threshold
      && (_curDataset()?.classes?.length ?? 0) === 2;
  }

  function _setTrainLoading(loading, modelId) {
    elTrainButtons.querySelectorAll('.mp-train-btn').forEach(btn => {
      if (btn.dataset.modelId === modelId) {
        btn.classList.toggle('loading', loading);
        btn.disabled = loading;
        if (loading) {
          btn.dataset.origText = btn.textContent;
          btn.textContent = 'Training…';
        } else if (btn.dataset.origText) {
          btn.textContent = btn.dataset.origText;
          delete btn.dataset.origText;
        }
      }
    });
  }

  // ── Spotlight: metrics + confusion matrix ──────────────────────────────────

  // Cost bar full-scale is dynamic: the highest cost seen so far this game (the
  // baseline is trained first, so it typically sets the scale and fills the bar).
  // Better models then show proportionally shorter bars. A fixed cap would peg
  // every model at 100% since real costs vary widely with the cost sliders.
  let _costScaleMax = 1e-6;

  function _costBarPct(cost) {
    _costScaleMax = Math.max(_costScaleMax, cost);
    return Math.max(0, Math.min(100, (cost / _costScaleMax) * 100));
  }

  // Single source of truth for the metric readouts: the spotlight card (value +
  // bar) and the colored labels beside the threshold slider stay in sync.
  function _renderMetrics(accuracy, macroF1, cost) {
    const accPct  = (accuracy * 100).toFixed(1) + '%';
    const f1Pct   = (macroF1  * 100).toFixed(1) + '%';
    const costStr = cost.toFixed(4);

    elValAcc.textContent  = accPct;
    elValF1.textContent   = f1Pct;
    elValCost.textContent = costStr;

    elBarAcc.style.width  = accPct;
    elBarF1.style.width   = f1Pct;
    elBarCost.style.width = _costBarPct(cost).toFixed(1) + '%';

    elThrAcc.textContent  = accPct;
    elThrF1.textContent   = f1Pct;
    elThrCost.textContent = costStr;
  }

  function _updateSpotlight(result) {
    elSpotlightEmpty.classList.add('hidden');
    elSpotlightContent.classList.remove('hidden');

    elModelName.textContent = result.label;

    _renderMetrics(result.accuracy, result.macro_f1, result.real_cost);

    _renderCM(result.cm);
  }

  // Focus-switch: click a log row to refocus spotlight without re-training.
  // For KNN, k is restored so the card matches the logged k; the backend
  // recomputes from the cached (KNN, k) CV.
  async function _focusModel(modelId, threshold = 0.5, knnK = null) {
    _hideTrap();
    if (_isKTunable(modelId) && knnK != null && state.gameState) {
      state.gameState.knn_k = knnK;
    }
    const data = CG.action(state.gameState, { type: 'train', model_id: modelId });
    if (data.result) {
      state.gameState = data.new_state;
      _updateSpotlight(data.result);

      if (_isKTunable(modelId)) {
        await _fetchKCurve(modelId, knnK);
      } else if (_isTunable(modelId)) {
        await _fetchSweep(modelId, threshold);
      } else {
        _hideTuners();
        state.sweepRows = null;
        state.kcurveRows = null;
      }
    }
    _highlightLogRow(modelId);
    elSpotlightPanel.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
  }

  function _highlightLogRow(modelId) {
    elLogTbody.querySelectorAll('tr').forEach(tr => {
      tr.classList.toggle('mp-log-focused', tr.dataset.modelId === modelId);
    });
  }

  // ── Confusion matrix (Plotly heatmap) ─────────────────────────────────────

  function _renderCM(cm) {
    const n         = cm.length;
    const classInfo = _curDataset()?.classes ?? [];

    // Reorder so event class(es) come first; preserve index order within each group.
    const displayOrder = [...Array(n).keys()].sort((a, b) => {
      const ae = classInfo[a]?.role === 'event' ? 0 : 1;
      const be = classInfo[b]?.role === 'event' ? 0 : 1;
      return ae - be || a - b;
    });

    const reordered = displayOrder.map(r => displayOrder.map(c => cm[r][c]));
    const labelsFwd = displayOrder.map(i => classInfo[i]?.name ?? String(i));

    const z        = [...reordered].reverse();   // Plotly y-axis is bottom-up
    const labelsRev = [...labelsFwd].reverse();
    const maxV     = Math.max(1, ...z.flat());

    // Binary only: after reorder event=row0, safe=row1; after reverse z[0]=safe, z[1]=event.
    // So z[1][0]=TP, z[1][1]=FN, z[0][0]=FP, z[0][1]=TN.
    const cellTag = n === 2 ? [['FP', 'TN'], ['TP', 'FN']] : null;

    // Cell values drawn via annotations only; texttemplate would double-render.
    const annotations = [];
    for (let i = 0; i < n; i++) {
      for (let j = 0; j < n; j++) {
        const v      = z[i][j];
        const bright = v > maxV * 0.5;
        annotations.push({
          x: j, y: i,
          text: String(v),
          font: { color: bright ? '#fff' : '#333', size: 13, weight: 'bold' },
          showarrow: false,
        });
        if (cellTag) {
          // Small corner label at top-left of cell (cell spans j±0.5, i±0.5).
          annotations.push({
            x: j - 0.46, y: i + 0.44,
            xanchor: 'left', yanchor: 'top',
            text: cellTag[i][j],
            font: { color: bright ? 'rgba(255,255,255,0.6)' : 'rgba(0,0,0,0.35)', size: 9 },
            showarrow: false,
          });
        }
      }
    }

    Plotly.react('mp-cm-chart', [{
      type: 'heatmap',
      z,
      colorscale: [[0, '#e8f0fb'], [1, '#2166ac']],
      showscale: false,
      hovertemplate: '%{z}<extra></extra>',
    }], {
      margin: { t: 10, b: n > 2 ? 60 : 45, l: 90, r: 10 },
      height: n > 2 ? 220 : 200,
      xaxis: {
        title: 'Predicted',
        tickvals: [...Array(n).keys()],
        ticktext: labelsFwd,
        tickangle: n > 2 ? -30 : 0,
      },
      yaxis: {
        title: 'Actual',
        tickvals: [...Array(n).keys()],
        ticktext: labelsRev,
      },
      annotations,
    }, PLOTLY_CFG);
  }

  // ── Threshold sweep ────────────────────────────────────────────────────────

  // startThreshold places the slider after the sweep loads. New trainings start
  // at the default 0.5 (not the optimum): the dashed marker shows where the
  // cost-optimal threshold is and the player must drag to it, since tuning is a
  // milestone. Revisiting a committed model via "View card" instead restores
  // that row's tuned threshold so the card matches the logged result.
  async function _fetchSweep(modelId, startThreshold = 0.5) {
    const data = CG.sweep(state.gameState, modelId);
    state.sweepRows = data.rows;
    elThresholdSlider.value    = startThreshold;
    elThresholdVal.textContent = startThreshold.toFixed(2);
    // Reveal the sweep column BEFORE drawing: Plotly sizes to the container's
    // current width, and a display:none column measures as zero, so a chart
    // drawn while hidden renders at the wrong width until the next resize.
    _showThresholdUI(true);
    _renderSweepChart(data.rows, data.best_t, startThreshold);
    _renderSweepRowAt(startThreshold);
    // Flexbox may still be settling on this frame; resize once it has so the
    // very first render fills the column instead of clipping on the right.
    requestAnimationFrame(() => Plotly.Plots.resize('mp-sweep-chart'));
  }

  // Snap to the nearest swept threshold and update the live metric readouts
  // and the confusion matrix from that row (no extra request).
  function _renderSweepRowAt(t) {
    if (!state.sweepRows?.length) return;
    const row = state.sweepRows.reduce((a, b) =>
      Math.abs(b.threshold - t) < Math.abs(a.threshold - t) ? b : a
    );
    _renderMetrics(row.accuracy, row.f1, row.cost);
    _renderCM(row.cm);
  }

  function _renderSweepChart(rows, bestT, userT) {
    const thresholds = rows.map(r => r.threshold);
    const costs      = rows.map(r => r.cost);

    // Single curve: business cost vs decision threshold. Cost is the lever the
    // player tunes against, so it is the only metric plotted here (the slider's
    // Acc / F1 / Cost readouts still report the other metrics for each setting).
    Plotly.react('mp-sweep-chart', [
      { x: thresholds, y: costs, name: 'Cost', line: { color: '#e45756' } },
    ], {
      margin: { t: 8, b: 36, l: 56, r: 12 },
      height: 230,
      showlegend: false,
      // Lock the x-axis to the full [0,1] threshold span (autorange off) so it
      // matches the slider range — otherwise it shrinks to the swept data
      // (0.05-0.95) and the user line slides past the plotted area at the ends.
      xaxis: { title: 'Threshold', range: [0, 1], autorange: false, automargin: true },
      yaxis: { title: 'Cost', nticks: 4, zeroline: false, automargin: true },
      // Two separate markers, kept distinct on purpose: a static grey dashed
      // line at the cost-optimal threshold (the target the player drags toward),
      // and a solid black line tracking the current slider position. The slider's
      // input handler relayouts ONLY shapes[1], so the optimal marker stays put.
      shapes: [
        {
          type: 'line', xref: 'x', yref: 'paper',
          x0: bestT, x1: bestT, y0: 0, y1: 1,
          line: { color: '#888', dash: 'dot', width: 1.5 },
        },
        {
          type: 'line', xref: 'x', yref: 'paper',
          x0: userT, x1: userT, y0: 0, y1: 1,
          line: { color: '#000', width: 2 },
        },
      ],
      // Label sits to the right of the dashed line at the top, not on top of it.
      annotations: [{
        x: bestT, xref: 'x', y: 1, yref: 'paper',
        xanchor: 'left', yanchor: 'top', xshift: 4,
        text: 'cost-optimal', showarrow: false,
        font: { size: 10, color: '#888' },
      }],
    }, PLOTLY_CFG);
  }

  elThresholdSlider.addEventListener('input', () => {
    const t = Number(elThresholdSlider.value);
    elThresholdVal.textContent = t.toFixed(2);
    if (!state.sweepRows) return;
    // Update metric readouts and confusion matrix from the nearest swept row.
    _renderSweepRowAt(t);

    // Move only the user-threshold line (shapes[1]); the grey cost-optimal
    // marker (shapes[0]) stays fixed so the player can see the gap to close.
    Plotly.relayout('mp-sweep-chart', { 'shapes[1].x0': t, 'shapes[1].x1': t });

    // Store threshold in game state for this model
    if (state.gameState) {
      const modelId = state.gameState.model_config?.model_id;
      if (modelId) state.gameState.thresholds = { ...state.gameState.thresholds, [modelId]: t };
    }
  });

  // ── KNN k validation curve ──────────────────────────────────────────────────

  // Mirrors the threshold sweep over the discrete k grid. The slider is an index
  // into kcurveRows; each row already carries (k, cost, f1, accuracy, cm), so
  // moving the slider updates the spotlight without another request.
  //
  // Plotly's log x-axis mixes two conventions: axis.range is in log10 units,
  // but data-referenced shapes/annotations (and traces) take the RAW value and
  // apply the log mapping themselves. So range uses _l10(k); shapes use k.
  const _l10 = v => Math.log10(v);

  async function _fetchKCurve(modelId, startK = null) {
    const data = CG.kcurve(state.gameState);
    state.kcurveRows = data.rows;

    const wantK = startK ?? state.gameState?.knn_k ?? 5;
    let idx = data.rows.findIndex(r => r.k === wantK);
    if (idx < 0) idx = data.rows.findIndex(r => r.k === data.best_k);
    if (idx < 0) idx = 0;

    elKSlider.max      = String(data.rows.length - 1);
    elKSlider.value    = String(idx);
    elKVal.textContent = String(data.rows[idx].k);
    if (state.gameState) state.gameState.knn_k = data.rows[idx].k;

    // Reveal the column BEFORE drawing so Plotly sizes to the real width.
    _showKtuneUI(true);
    _renderKCurveChart(data.rows, data.best_k, data.rows[idx].k);
    _renderKRowAt(idx);
    requestAnimationFrame(() => Plotly.Plots.resize('mp-kcurve-chart'));
  }

  // Update the live metric readouts and confusion matrix from a swept k row.
  function _renderKRowAt(idx) {
    const row = state.kcurveRows?.[idx];
    if (!row) return;
    _renderMetrics(row.accuracy, row.f1, row.cost);
    _renderCM(row.cm);
    elKAcc.textContent  = (row.accuracy * 100).toFixed(1) + '%';
    elKF1.textContent   = (row.f1 * 100).toFixed(1) + '%';
    elKCost.textContent = row.cost.toFixed(4);
  }

  function _renderKCurveChart(rows, bestK, userK) {
    const ks    = rows.map(r => r.k);
    const costs = rows.map(r => r.cost);
    Plotly.react('mp-kcurve-chart', [
      { x: ks, y: costs, mode: 'lines+markers', name: 'Cost', line: { color: '#e45756' } },
    ], {
      margin: { t: 8, b: 40, l: 56, r: 12 },
      height: 230,
      showlegend: false,
      // Lock the log x-axis to the grid extent (autorange off): Plotly's log
      // autorange pads generously, leaving the first/last k inset with empty
      // space. A tight range makes the points span the full plot width.
      xaxis: {
        title: 'k (neighbours)', type: 'log',
        range: [_l10(ks[0]) - 0.04, _l10(ks[ks.length - 1]) + 0.04], autorange: false,
        tickvals: ks, ticktext: ks.map(String), automargin: true,
      },
      yaxis: { title: 'Cost', nticks: 4, zeroline: false, automargin: true },
      // Grey dashed line at the cost-optimal k; solid black line tracks the
      // current slider. Shapes take raw k (Plotly applies the log mapping).
      shapes: [
        { type: 'line', xref: 'x', yref: 'paper', x0: bestK, x1: bestK, y0: 0, y1: 1, line: { color: '#888', dash: 'dot', width: 1.5 } },
        { type: 'line', xref: 'x', yref: 'paper', x0: userK, x1: userK, y0: 0, y1: 1, line: { color: '#000', width: 2 } },
      ],
      annotations: [{
        x: bestK, xref: 'x', y: 1, yref: 'paper',
        xanchor: 'left', yanchor: 'top', xshift: 4,
        text: 'cost-optimal', showarrow: false, font: { size: 10, color: '#888' },
      }],
    }, PLOTLY_CFG);
  }

  elKSlider.addEventListener('input', () => {
    const idx = Number(elKSlider.value);
    const row = state.kcurveRows?.[idx];
    if (!row) return;
    elKVal.textContent = String(row.k);
    _renderKRowAt(idx);
    Plotly.relayout('mp-kcurve-chart', { 'shapes[1].x0': row.k, 'shapes[1].x1': row.k });
    if (state.gameState) state.gameState.knn_k = row.k;
  });

  elKCommitBtn.addEventListener('click', () => {
    if (!state.gameState) return;
    const modelId = state.gameState.model_config?.model_id;
    if (!modelId) return;
    _appendLogRow({
      model_id:    modelId,
      model_label: elModelName.textContent,
      threshold:   null,
      k:           state.gameState.knn_k,
      accuracy:    parseFloat(elValAcc.textContent) / 100,
      macro_f1:    parseFloat(elValF1.textContent)  / 100,
      real_cost:   parseFloat(elValCost.textContent),
    });
  });

  // ── Commit to log ──────────────────────────────────────────────────────────

  elCommitBtn.addEventListener('click', () => {
    if (!state.gameState) return;
    const modelId    = state.gameState.model_config?.model_id;
    if (!modelId) return;
    const threshold  = Number(elThresholdSlider.value);
    const accuracy   = parseFloat(elValAcc.textContent) / 100;
    const macro_f1   = parseFloat(elValF1.textContent)  / 100;
    const real_cost  = parseFloat(elValCost.textContent);
    const model_label = elModelName.textContent;

    _appendLogRow({ model_id: modelId, model_label, threshold, accuracy, macro_f1, real_cost });
  });

  // ── Experiment log ─────────────────────────────────────────────────────────

  function _appendLogRow(entry) {
    state.log.unshift(entry);

    elLogEmpty.classList.add('hidden');
    elLogTable.classList.remove('hidden');

    _renderLog();

    // Draw the eye to the freshly committed row: the commit button lives in the
    // action pane, far from the log, so without this the result lands unseen.
    // _renderLog rebuilds the body; newest is prepended so the new entry is always the first row.
    const newRow = elLogTbody.firstElementChild;
    if (newRow) {
      newRow.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
      newRow.classList.remove('mp-log-flash');
      void newRow.offsetWidth;            // force reflow so the animation restarts
      newRow.classList.add('mp-log-flash');
      newRow.addEventListener('animationend',
        () => newRow.classList.remove('mp-log-flash'), { once: true });
    }
  }

  // Rebuild the whole log body. Metric values carry the same colors as the
  // spotlight model-card bars, and the best value in each metric column is
  // bolded (highest accuracy / F1, lowest cost) — recomputed on every append
  // since adding a row can change which value wins.
  function _renderLog() {
    const bestAcc  = Math.max(...state.log.map(e => e.accuracy));
    const bestF1   = Math.max(...state.log.map(e => e.macro_f1));
    const bestCost = Math.min(...state.log.map(e => e.real_cost));

    const focused = elLogTbody.querySelector('tr.mp-log-focused')?.dataset.modelId ?? null;

    elLogTbody.innerHTML = '';
    state.log.forEach(entry => {
      const tr = document.createElement('tr');
      tr.dataset.modelId = entry.model_id;
      if (entry.model_id === focused) tr.classList.add('mp-log-focused');

      const accBold  = entry.accuracy  === bestAcc  ? ' mp-cell-best' : '';
      const f1Bold   = entry.macro_f1  === bestF1   ? ' mp-cell-best' : '';
      const costBold = entry.real_cost === bestCost ? ' mp-cell-best' : '';

      const tuneCell = entry.k != null
        ? `k=${entry.k}`
        : (entry.threshold === null ? '-' : entry.threshold.toFixed(2));
      const knnKAttr = entry.k == null ? '' : entry.k;

      const costCell = state.showCost
        ? `<td class="mp-cell-cost${costBold}">${entry.real_cost.toFixed(4)}</td>`
        : '';
      tr.innerHTML = `
        <td>${entry.model_label}</td>
        <td>${tuneCell}</td>
        <td class="mp-cell-acc${accBold}">${(entry.accuracy * 100).toFixed(1)}%</td>
        <td class="mp-cell-f1${f1Bold}">${(entry.macro_f1 * 100).toFixed(1)}%</td>
        ${costCell}
        <td class="mp-log-actions">
          <button class="mp-viewcard-btn" data-model-id="${entry.model_id}"
                  data-threshold="${entry.threshold === null ? '' : entry.threshold}"
                  data-knn-k="${knnKAttr}"
                  title="Show this model's card">View card</button>
          <button class="mp-rowship-btn" data-model-id="${entry.model_id}"
                  data-threshold="${entry.threshold === null ? '' : entry.threshold}"
                  data-knn-k="${knnKAttr}"
                  title="Ship this model">Ship</button>
        </td>
      `;
      elLogTbody.appendChild(tr);
    });
  }

  elLogTbody.addEventListener('click', e => {
    const viewBtn = e.target.closest('.mp-viewcard-btn');
    if (viewBtn) {
      const t = viewBtn.dataset.threshold === '' ? 0.5 : Number(viewBtn.dataset.threshold);
      const k = viewBtn.dataset.knnK === '' ? null : Number(viewBtn.dataset.knnK);
      _focusModel(viewBtn.dataset.modelId, t, k);
      return;
    }

    const shipBtn = e.target.closest('.mp-rowship-btn');
    if (shipBtn) {
      const t = shipBtn.dataset.threshold === '' ? null : Number(shipBtn.dataset.threshold);
      const k = shipBtn.dataset.knnK === '' ? null : Number(shipBtn.dataset.knnK);
      _shipModel(shipBtn.dataset.modelId, t, shipBtn, k);
    }
  });

  // ── Trap callout ───────────────────────────────────────────────────────────

  function _showTrap(message) {
    _setRichText(elTrap, message);
    elTrap.classList.remove('hidden');
  }

  function _hideTrap() {
    elTrap.classList.add('hidden');
  }

  function _showQuip(text) {
    if (!text) { _hideQuip(); return; }
    _setRichText(elQuip, text);
    elQuip.classList.remove('hidden');
  }

  function _hideQuip() {
    elQuip.classList.add('hidden');
  }

  // ── Ship ───────────────────────────────────────────────────────────────────

  // Ship exactly the candidate the student clicked in the log. The backend is
  // stateless and ships state.model_config.model_id at thresholds[model_id], so
  // we build a one-off request state targeting this row's model + (possibly
  // older) threshold. We do NOT mutate the live game focus: the threshold slider
  // edits whichever model is focused, so moving focus here would mis-target it.
  async function _shipModel(modelId, threshold, btn, knnK = null) {
    if (!state.gameState) return;

    const shipState = {
      ...state.gameState,
      model_config: { ...state.gameState.model_config, model_id: modelId },
      thresholds: threshold === null
        ? state.gameState.thresholds
        : { ...state.gameState.thresholds, [modelId]: threshold },
      knn_k: knnK != null ? knnK : state.gameState.knn_k,
    };

    const data = CG.ship(shipState, state.trapHits);
    _renderShipResult(data, modelId, knnK);
  }

  function _renderShipResult(score, modelId, knnK) {
    const checklist = score.milestones.map(m => `
      <li class="${m.achieved ? 'mp-ms-done' : 'mp-ms-miss'}">
        <span class="mp-ms-icon">${m.achieved ? '&#10003;' : '&#10007;'}</span>
        <span class="mp-ms-label">${m.label}</span>
        <span class="mp-ms-pts">+${m.points}</span>
      </li>`).join('');

    const penaltyRow = score.traps_hit > 0 ? `
      <li class="mp-ms-penalty">
        <span class="mp-ms-icon">&#8722;</span>
        <span class="mp-ms-label">${score.traps_hit} trap${score.traps_hit === 1 ? '' : 's'} hit</span>
        <span class="mp-ms-pts">&#8722;${score.trap_penalty_total}</span>
      </li>` : '';

    const accPct = (score.test_accuracy * 100).toFixed(1) + '%';
    const f1Pct  = (score.test_f1       * 100).toFixed(1) + '%';
    const costRow = state.showCost ? `
          <div class="mp-metric-row">
            <span class="mp-metric-label">Business cost</span>
            <div class="mp-bar-track"><div class="mp-bar mp-bar-cost" style="width:${_costBarPct(score.test_cost).toFixed(1)}%"></div></div>
            <span class="mp-metric-val">${score.test_cost.toFixed(4)}</span>
          </div>` : '';

    const modelMeta = state.config?.models?.[modelId];
    let tuningNote = '';
    if (modelId === 'knn') {
      tuningNote = ` &middot; k&nbsp;=&nbsp;${knnK ?? state.gameState?.knn_k ?? 5}`;
    } else if (modelMeta?.tunable_threshold) {
      tuningNote = ` &middot; &tau;&nbsp;=&nbsp;${score.threshold.toFixed(2)}`;
    }

    elShipContent.innerHTML = `
      <div class="mp-ship-cols">
        <div class="mp-ship-left">
          <div class="mp-score-big">${score.score}<span class="mp-score-max">/100</span></div>
          <div class="mp-score-verdict">${_scoreVerdict(score.score)}</div>
          <ul class="mp-milestones">${checklist}${penaltyRow}</ul>
          <p class="mp-data-note">Shipped <strong>${score.model_label}</strong>${tuningNote}</p>
        </div>
        <div class="mp-ship-right">
          <div class="mp-ship-right-title">Test set metrics</div>
          <div class="mp-metric-bars">
            <div class="mp-metric-row">
              <span class="mp-metric-label">Accuracy</span>
              <div class="mp-bar-track"><div class="mp-bar mp-bar-acc" style="width:${accPct}"></div></div>
              <span class="mp-metric-val">${accPct}</span>
            </div>
            <div class="mp-metric-row">
              <span class="mp-metric-label">Macro F1</span>
              <div class="mp-bar-track"><div class="mp-bar mp-bar-f1" style="width:${f1Pct}"></div></div>
              <span class="mp-metric-val">${f1Pct}</span>
            </div>
            ${costRow}
          </div>
          <p class="mp-data-note">Same bar scale as training</p>
          <div style="text-align:right;margin-top:0.75rem">
            <button id="mp-play-again-btn" class="btn-reveal mp-restart-btn">Play again</button>
          </div>
        </div>
      </div>
    `;
    el('mp-play-again-btn').addEventListener('click', _resetToSetup);
    elShipResult.classList.remove('hidden');
    _lockGame();
    elShipResult.scrollIntoView({ behavior: 'smooth', block: 'start' });
  }

  function _lockGame() {
    elGamePanels.classList.add('mp-game-over');
  }

  function _scoreVerdict(s) {
    if (s >= 90) return 'excellent - thorough and disciplined.';
    if (s >= 67) return 'good - a solid modeling run.';
    if (s >= 34) return 'getting there - keep exploring before you ship.';
    return 'incomplete - climb the full ladder before you ship.';
  }

  // Clear all game state and return to the setup screen for a fresh game.
  // Shared by "Play again" (after shipping) and the info-bar "Restart" button.
  function _resetToSetup() {
    elShipResult.classList.add('hidden');
    elGamePanels.classList.remove('mp-game-over');
    elGamePanels.classList.add('hidden');
    _hideStageOverlay();
    elRevealRow.classList.remove('hidden');
    elRevealGameBtn.disabled = false;
    elEdaPanel.classList.remove('hidden');
    elGame.classList.add('hidden');
    elSetupDetail.classList.add('hidden');
    elSetup.classList.remove('hidden');
    state.gameState       = null;
    state.availableTrains = [];
    state.trapTrains      = [];
    state.availableExplores = [];
    state.trapHits        = 0;
    _edaFeatureInspected  = false;
    state.log             = [];
    state.sweepRows       = null;
    state.kcurveRows      = null;
    _costScaleMax         = 1e-6;   // reset the dynamic cost-bar scale
    elLogTbody.innerHTML  = '';
    elExploreButtons.innerHTML = '';
    elLogTable.classList.add('hidden');
    elLogEmpty.classList.remove('hidden');
    elSpotlightContent.classList.add('hidden');
    elSpotlightEmpty.classList.remove('hidden');
    _hideTrap();        // clear any lingering trap warning
    _hideQuip();        // clear Mr. Twain's last remark from the previous game
    _hideTuners();      // hide both tuner panels from the last model
  }

  // ── Bootstrap ─────────────────────────────────────────────────────────────

  registerDemo('classification_game', { bootstrap: async function () {
    if (state.gameState) return;   // a game is in progress — leave it be
    elSetup.classList.remove('hidden');
    elGame.classList.add('hidden');
    try {
      await _fetchDatasets();
      _renderDatasetCards();
      if (!state.dataset && state.datasets?.length) {
        const defaultDs = state.datasets.find(d => d.id === 'wine') ?? state.datasets[0];
        _selectDataset(defaultDs.id);
      }
    } catch (err) {
      console.error(err);
    }
  } });
})();
