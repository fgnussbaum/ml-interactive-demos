(() => {
  // ── constants ─────────────────────────────────────────────────────────────
  const SHAP_POS = '#2166ac';  // positive Shapley value (price up) — RdBu blue
  const SHAP_NEG = '#b2182b';  // negative Shapley value (price down) — RdBu red
  const RED      = '#c0392b';  // trend line only
  const GRAY     = '#888888';
  const DOT_COLORS = ['#2166ac', '#d6604d', '#1a9641', '#762a83'];

  const FEAT_LABELS = {
    MedInc:   'Median income',
    HouseAge: 'House age',
    AveRooms: 'Avg rooms',
    Latitude: 'Latitude',
  };

  // compact column headers for the narrow house table (units already shown in cells via FEAT_FMT)
  const FEAT_SHORT = {
    MedInc:   'Income',
    HouseAge: 'Age',
    AveRooms: 'Rooms',
    Latitude: 'Lat',
  };

  const FEAT_FMT = {
    MedInc:   v => `$${(v * 10).toFixed(0)}K/yr`,
    HouseAge: v => `${v.toFixed(0)} yrs`,
    AveRooms: v => `${v.toFixed(1)} rms`,
    Latitude: v => `${v.toFixed(2)}°N`,
  };

  const SCATTER_LAYOUT_BASE = {
    margin: { t: 30, b: 45, l: 45, r: 8 },
    showlegend: false,
    plot_bgcolor: '#fff',
    paper_bgcolor: '#fff',
    xaxis: { showgrid: true, gridcolor: '#eee', zeroline: false },
    yaxis: { showgrid: true, gridcolor: '#eee', zeroline: false, title: { text: 'Price ($K)', font: { size: 10 } } },
  };

  // ── state ─────────────────────────────────────────────────────────────────
  let data = null;
  let activeSample = null;
  let activeFeatureIdx = 0;
  let scatterReady = false;
  // 0=initial, 1=house table shown, 2=waterfall shown (auto-explained for the first house), 3=global summary shown
  let step = 0;

  const el = id => document.getElementById(id);

  function _shapleyBootstrap() {
    getJSON('data/shapley.json')
      .then(d => {
        data = d;
        _renderScatter();
        _renderHouseTable();
        _wireButtons();
        el('shap-reveal-1-wrap').classList.remove('hidden');

        const sel = el('shap-feature-select');
        d.features.forEach((f, i) => {
          const opt = document.createElement('option');
          opt.value = i;
          opt.textContent = FEAT_LABELS[f] || f;
          sel.appendChild(opt);
        });
        sel.addEventListener('change', () => {
          activeFeatureIdx = parseInt(sel.value);
          if (activeSample) _renderCoalitionTable();
        });
      });
  }

  // ── scatter plots ─────────────────────────────────────────────────────────
  function _renderScatter() {
    const { features, scatter, feature_means, baseline } = data;
    const yAll = scatter.y;
    const yMin = Math.min(...yAll);
    const yMax = Math.max(...yAll);

    features.forEach((feat, fi) => {
      const div = el(`shap-sc-${fi}`);

      const bg = {
        type: 'scatter', mode: 'markers',
        x: scatter.x[fi], y: yAll,
        marker: { color: '#aac4de', size: 3, opacity: 0.4 },
        hoverinfo: 'skip',
      };

      const trend = {
        type: 'scatter', mode: 'lines',
        x: scatter.trend[fi].x, y: scatter.trend[fi].y,
        line: { color: RED, width: 1.8 },
        hoverinfo: 'skip',
      };

      // reference cross at (mean, baseline) — trace 2
      const refMark = {
        type: 'scatter', mode: 'markers',
        x: [feature_means[fi]], y: [baseline],
        marker: { color: GRAY, size: 10, symbol: 'x-thin', line: { color: GRAY, width: 1.5 } },
        hovertemplate: `Reference: ${FEAT_LABELS[feat] || feat}=%{x:.2f}<br>$%{y:.0f}K<extra></extra>`,
        showlegend: false,
      };

      // house dots — trace 3, starts empty until panel 1 is revealed
      const highlight = {
        type: 'scatter', mode: 'markers',
        x: [], y: [],
        marker: { color: GRAY, size: 10, symbol: 'circle' },
        showlegend: false,
      };

      const isLogX = feat === 'AveRooms';
      const layout = {
        ...SCATTER_LAYOUT_BASE,
        height: 200,
        title: { text: FEAT_LABELS[feat] || feat, font: { size: 11 }, x: 0.5 },
        xaxis: {
          ...SCATTER_LAYOUT_BASE.xaxis,
          ...(isLogX ? { type: 'log' } : {}),
        },
        yaxis: {
          ...SCATTER_LAYOUT_BASE.yaxis,
          range: [yMin - 10, yMax + 10],
          title: fi === 0 ? SCATTER_LAYOUT_BASE.yaxis.title : { text: '' },
          showticklabels: fi === 0,
        },
      };

      Plotly.newPlot(div, [bg, trend, refMark, highlight], layout, PLOTLY_CFG);
    });

    scatterReady = true;
  }

  function _showAllScatterDots() {
    if (!scatterReady) return;
    const samples = Object.values(data.samples);
    const colors = Object.keys(data.samples).map((_, si) => DOT_COLORS[si] || '#e67e22');
    data.features.forEach((_, fi) => {
      Plotly.restyle(el(`shap-sc-${fi}`), {
        x: [samples.map(s => s.feature_values[fi])],
        y: [samples.map(s => s.actual_price)],
        'marker.color': [colors],
        'marker.size': [10],
      }, [3]);
    });
  }

  function _highlightScatterDot(sampleName) {
    if (!scatterReady) return;
    const keys = Object.keys(data.samples);
    const sel = keys.indexOf(sampleName);
    const sizes = keys.map((_, si) => si === sel ? 14 : 7);
    data.features.forEach((_, fi) => {
      Plotly.restyle(el(`shap-sc-${fi}`), { 'marker.size': [sizes] }, [3]);
    });
  }

  // ── house table ───────────────────────────────────────────────────────────
  function _renderHouseTable() {
    const { features, samples, feature_means, baseline } = data;
    const sampleEntries = Object.entries(samples);

    const thFeat = features.map(f => `<th>${FEAT_SHORT[f] || f}</th>`).join('');
    const header = `<tr><th>Region</th>${thFeat}<th>Predicted price</th><th></th></tr>`;

    const sampleRows = sampleEntries.map(([name, s], si) => {
      const color = DOT_COLORS[si] || '#e67e22';
      const tdFeat = features.map((f, fi) =>
        `<td>${FEAT_FMT[f] ? FEAT_FMT[f](s.feature_values[fi]) : s.feature_values[fi]}</td>`
      ).join('');
      return `<tr class="shap-house-row" data-sample="${name}">
        <td><span class="shap-color-dot" style="background:${color}"></span>${name}</td>
        ${tdFeat}
        <td class="shap-pred-col">$${s.prediction.toFixed(0)}K</td>
        <td><button class="btn-reveal shap-explain-btn" data-sample="${name}">Explain</button></td>
      </tr>`;
    }).join('');

    const tdRefFeat = features.map((f, fi) =>
      `<td>${FEAT_FMT[f] ? FEAT_FMT[f](feature_means[fi]) : feature_means[fi]}</td>`
    ).join('');
    const refRow = `<tr class="shap-house-row shap-ref-row">
      <td><span class="shap-table-cross"></span>Reference</td>
      ${tdRefFeat}
      <td class="shap-pred-col">$${baseline.toFixed(0)}K</td>
      <td></td>
    </tr>`;

    el('shap-house-table-wrap').innerHTML = `
      <table class="shap-house-table">
        <thead>${header}</thead>
        <tbody>${sampleRows}${refRow}</tbody>
      </table>`;

    // clicking anywhere in a sample row (including its Explain button, via bubbling) explains that house
    el('shap-house-table-wrap').querySelectorAll('.shap-house-row[data-sample]').forEach(row => {
      row.addEventListener('click', () => _explainHouse(row.dataset.sample));
    });
  }

  function _explainHouse(name) {
    activeSample = name;

    // highlight active row, toggle explain button active state
    document.querySelectorAll('#shap-house-table-wrap .shap-house-row').forEach(r =>
      r.classList.toggle('shap-row-active', r.dataset.sample === name)
    );
    document.querySelectorAll('.shap-explain-btn').forEach(b =>
      b.classList.toggle('active', b.dataset.sample === name)
    );

    // reveal legend selected item on first use
    el('shap-legend-selected').classList.remove('hidden');

    // update legend dot color to match scatter point
    const sIdx = Object.keys(data.samples).indexOf(name);
    const dotColor = DOT_COLORS[sIdx] || '#e67e22';
    const legendDot = document.querySelector('.shap-legend-dot');
    if (legendDot) legendDot.style.background = dotColor;

    _highlightScatterDot(name);
    el('shap-desc').textContent = data.samples[name].desc;
    el('shap-desc').classList.remove('hidden');

    if (step < 2) {
      step = 2;
      el('shap-panel-waterfall').classList.remove('hidden');
      el('shap-reveal-summary-wrap').classList.remove('hidden');
    }

    _renderWaterfall(name);
    _renderCoalitionTable();
    if (step >= 3) _renderSummary();
  }

  // ── button wiring ─────────────────────────────────────────────────────────
  function _wireButtons() {
    el('shap-reveal-1').addEventListener('click', () => {
      el('shap-reveal-1-wrap').classList.add('hidden');
      step = 1;
      el('shap-panel-selector').classList.remove('hidden');
      _showAllScatterDots();
      // pre-populate the explanation for the first house so panel 1 doesn't
      // resize when the user clicks Explain for the first time
      _explainHouse(Object.keys(data.samples)[0]);
    });

    el('shap-coalition-reveal').addEventListener('click', () => {
      const panel = el('shap-panel-coalition');
      const show = panel.classList.contains('hidden');
      panel.classList.toggle('hidden', !show);
      el('shap-coalition-reveal').classList.toggle('active', show);
    });

    el('shap-reveal-summary').addEventListener('click', () => {
      el('shap-reveal-summary-wrap').classList.add('hidden');
      step = 3;
      el('shap-panel-summary').classList.remove('hidden');
      requestAnimationFrame(() => _renderSummary());
    });
  }

  // ── waterfall ─────────────────────────────────────────────────────────────
  function _renderWaterfall(name) {
    const s = data.samples[name];
    const sv = s.shap_values;
    const baseline = data.baseline;

    const order = sv.map((v, i) => i).sort((a, b) => Math.abs(sv[b]) - Math.abs(sv[a]));
    const featNames = order.map(i => FEAT_LABELS[data.features[i]] || data.features[i]);
    const vals = order.map(i => sv[i]);
    const colors = vals.map(v => v >= 0 ? SHAP_POS : SHAP_NEG);

    const traces = [];
    let running = baseline;
    for (let k = 0; k < vals.length; k++) {
      const v = vals[k];
      traces.push({
        type: 'bar', orientation: 'h',
        y: [featNames[k]],
        x: [Math.abs(v)],
        base: [Math.min(running, running + v)],
        marker: { color: colors[k] },
        text: [`${v >= 0 ? '+' : ''}${v.toFixed(0)}K`],
        textposition: 'inside', insidetextanchor: 'middle',
        textfont: { color: '#fff', size: 11 },
        hovertemplate: `${featNames[k]}: ${v >= 0 ? '+' : ''}$${Math.abs(v).toFixed(0)}K<extra></extra>`,
        showlegend: false,
      });
      running += v;
    }

    const xMin = Math.min(baseline, s.prediction) - 30;
    const xMax = Math.max(baseline, s.prediction) + 30;
    const yQ1 = vals.length * 0.25;
    const yQ3 = vals.length * 0.75;

    const layout = {
      height: 220,
      margin: { t: 20, b: 50, l: 140, r: 20 },
      barmode: 'overlay',
      plot_bgcolor: '#fff', paper_bgcolor: '#fff',
      xaxis: {
        title: 'Predicted price ($K)',
        range: [Math.max(0, xMin), xMax],
        showgrid: true, gridcolor: '#eee', zeroline: false,
      },
      yaxis: { autorange: 'reversed', showgrid: false },
      shapes: [
        { type: 'line', x0: baseline, x1: baseline, y0: -0.5, y1: vals.length - 0.5,
          line: { color: GRAY, dash: 'dot', width: 1.5 } },
        { type: 'line', x0: s.prediction, x1: s.prediction, y0: -0.5, y1: vals.length - 0.5,
          line: { color: '#222', dash: 'dash', width: 1.5 } },
      ],
      annotations: [
        { x: baseline, xanchor: 'center', y: yQ1, yanchor: 'middle',
          text: `Reference value<br>$${baseline.toFixed(0)}K`, showarrow: false,
          font: { color: GRAY, size: 10 }, bgcolor: 'rgba(255,255,255,0.85)', borderpad: 2 },
        { x: s.prediction, xanchor: 'center', y: yQ3, yanchor: 'middle',
          text: `Prediction<br>$${s.prediction.toFixed(0)}K`, showarrow: false,
          font: { color: '#222', size: 10 }, bgcolor: 'rgba(255,255,255,0.85)', borderpad: 2 },
      ],
      showlegend: false,
    };

    Plotly.react(el('shap-waterfall'), traces, layout, PLOTLY_CFG);
  }

  // ── coalition table ───────────────────────────────────────────────────────
  function _renderCoalitionTable() {
    const s = data.samples[activeSample];
    const fi = activeFeatureIdx;
    const rows = s.coalition_tables[String(fi)];
    const shap_val = s.shap_values[fi];
    const featLabel = FEAT_LABELS[data.features[fi]] || data.features[fi];

    const n = data.features.length;
    const nFact = Array.from({length: n}, (_, i) => i + 1).reduce((a, b) => a * b, 1);

    const header = `<tr>
      <th>Features already known</th>
      <th>Pred w/o ${featLabel}</th>
      <th>Pred with ${featLabel}</th>
      <th>${featLabel} adds ($K)</th>
      <th>Orderings / Weight</th>
      <th>Weighted ($K)</th>
    </tr>`;

    const bodyRows = rows.map(r => {
      const cls = r.marginal >= 0 ? 'shap-marginal-pos' : 'shap-marginal-neg';
      const sign = r.marginal >= 0 ? '+' : '-';
      const count = Math.round(r.weight * nFact);
      const weighted = r.marginal * r.weight;
      const wCls = weighted >= 0 ? 'shap-marginal-pos' : 'shap-marginal-neg';
      const wSign = weighted >= 0 ? '+' : '-';
      return `<tr>
        <td>${r.coalition}</td>
        <td>$${r.pred_without.toFixed(0)}K</td>
        <td>$${r.pred_with.toFixed(0)}K</td>
        <td class="${cls}">${sign}$${Math.abs(r.marginal).toFixed(0)}K</td>
        <td>${count} of ${nFact} / ${r.weight.toFixed(2)}</td>
        <td class="${wCls}">${wSign}$${Math.abs(weighted).toFixed(1)}K</td>
      </tr>`;
    }).join('');

    const avgCls = shap_val >= 0 ? 'shap-marginal-pos' : 'shap-marginal-neg';
    const avgSign = shap_val >= 0 ? '+' : '-';
    const avgRow = `<tr class="shap-avg-row">
      <td>SHAP (weighted sum)</td>
      <td></td><td></td><td></td><td></td>
      <td class="${avgCls}">${avgSign}$${Math.abs(shap_val).toFixed(0)}K</td>
    </tr>`;

    el('shap-coalition-table-wrap').innerHTML = `
      <table class="shap-coalition-table">
        <thead>${header}</thead>
        <tbody>${bodyRows}${avgRow}</tbody>
      </table>`;
  }

  // ── global summary: importance + signed SHAP distribution ────────────────
  function _renderSummary() {
    const summary = data.summary;
    const order = summary.mean_abs_shap
      .map((_, i) => i)
      .sort((a, b) => summary.mean_abs_shap[b] - summary.mean_abs_shap[a]);
    const featNames = order.map(i => FEAT_LABELS[data.features[i]] || data.features[i]);

    // --- left: global feature importance (mean |SHAP| over the background sample) ---
    const impVals = order.map(i => summary.mean_abs_shap[i]);
    const impTrace = {
      type: 'bar', orientation: 'h',
      y: featNames, x: impVals,
      marker: { color: SHAP_POS },
      text: impVals.map(v => `${v.toFixed(1)}K`),
      textposition: 'outside',
      hovertemplate: '%{y}: %{x:.1f}K<extra></extra>',
      showlegend: false,
    };
    const impLayout = {
      height: 340,
      margin: { t: 30, b: 45, l: 140, r: 50 },
      title: { text: 'Mean |Shapley value| across houses', font: { size: 13 }, x: 0.5 },
      plot_bgcolor: '#fff', paper_bgcolor: '#fff',
      xaxis: { title: 'Mean |SHAP| ($K)', showgrid: true, gridcolor: '#eee', zeroline: false },
      yaxis: { autorange: 'reversed', showgrid: false },
      showlegend: false,
    };

    // --- right: signed SHAP distribution (beeswarm; color = that house's feature value) ---
    const distTraces = [];
    order.forEach((fi, row) => {
      const xs = summary.shap_values.map(r => r[fi]);
      const fvals = summary.feature_values.map(r => r[fi]);
      const fMin = Math.min(...fvals), fMax = Math.max(...fvals);
      const fnorm = fvals.map(v => (v - fMin) / ((fMax - fMin) || 1));
      // deterministic per-point jitter (hashed from row+index) so the strip looks
      // identical across re-renders — points must stay comparable when switching houses
      const ys = xs.map((_, idx) => {
        const h = Math.sin((row * summary.n + idx) * 12.9898) * 43758.5453;
        return row + (h - Math.floor(h) - 0.5) * 0.6;
      });
      distTraces.push({
        type: 'scatter', mode: 'markers',
        x: xs, y: ys,
        marker: { color: fnorm, coloraxis: 'coloraxis', size: 6, opacity: 0.7, line: { width: 0 } },
        hovertemplate: `${featNames[row]}<br>SHAP %{x:+.0f}K<extra></extra>`,
        showlegend: false,
      });
    });

    // diamond: the house currently selected for explanation, at its exact row positions
    if (activeSample) {
      const s = data.samples[activeSample];
      const si = Object.keys(data.samples).indexOf(activeSample);
      distTraces.push({
        type: 'scatter', mode: 'markers',
        x: order.map(fi => s.shap_values[fi]),
        y: order.map((_, row) => row),
        marker: { color: DOT_COLORS[si] || '#e67e22', size: 11, symbol: 'diamond', line: { color: '#fff', width: 1.5 } },
        text: order.map(fi => FEAT_LABELS[data.features[fi]] || data.features[fi]),
        hovertemplate: `${activeSample}<br>%{text}: %{x:+.0f}K<extra></extra>`,
        showlegend: false,
      });
    }

    const distLayout = {
      height: 340,
      margin: { t: 30, b: 45, l: 140, r: 90 },
      title: { text: `Signed SHAP distribution  (n=${summary.n} houses)`, font: { size: 13 }, x: 0.5 },
      plot_bgcolor: '#fff', paper_bgcolor: '#fff',
      xaxis: { title: 'Shapley value: price move ($K)', showgrid: true, gridcolor: '#eee', zeroline: true, zerolinecolor: '#bbb' },
      yaxis: { tickvals: order.map((_, i) => i), ticktext: featNames, autorange: 'reversed', showgrid: false },
      coloraxis: {
        colorscale: 'RdBu', reversescale: true, cmin: 0, cmax: 1,
        colorbar: { title: { text: 'Feature value', font: { size: 9 } }, tickvals: [0, 1], ticktext: ['low', 'high'], len: 1, x: 1.02 },
      },
      showlegend: false,
    };

    Plotly.react(el('shap-summary-importance'),   [impTrace],  impLayout,  PLOTLY_CFG);
    Plotly.react(el('shap-summary-distribution'), distTraces, distLayout, PLOTLY_CFG);
  }

  registerDemo('shapley', { bootstrap: _shapleyBootstrap });
})();
