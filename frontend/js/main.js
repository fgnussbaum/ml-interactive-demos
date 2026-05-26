function _loadScript(src) {
  return new Promise((resolve, reject) => {
    const el = document.createElement('script');
    el.src = src;
    el.onload = resolve;
    el.onerror = reject;
    document.head.appendChild(el);
  });
}

// ── Sidebar toggle ────────────────────────────────────────────────────────────

const toggleBtn = document.getElementById('sidebar-toggle');
const sidebar   = document.getElementById('sidebar');

toggleBtn.addEventListener('click', () => {
  document.body.classList.toggle('sidebar-collapsed');
  toggleBtn.textContent = document.body.classList.contains('sidebar-collapsed') ? '›' : '‹';
});

sidebar.addEventListener('transitionend', e => {
  if (e.propertyName !== 'width') return;
  // Notify canvas demos and Plotly that layout changed
  window.dispatchEvent(new Event('resize'));
  // Force-resize any Plotly plots in the active demo section
  const active = document.querySelector('.demo-section.active');
  if (!active) return;
  active.querySelectorAll('.js-plotly-plot').forEach(div => {
    if (window.Plotly) Plotly.Plots.resize(div);
  });
});

// ── Lazy demo loader ──────────────────────────────────────────────────────────

const content = document.getElementById('content');
const loaded  = new Set();

const DEMOS = {
  start:                  { partial: '/partials/start.html' },
  regression:             { partial: '/partials/regression.html',             script: '/js/demos/regression.js' },
  overfitting:            { partial: '/partials/overfitting.html',            script: '/js/demos/overfitting.js',            bootstrap: '_overfittingBootstrap' },
  classification:         { partial: '/partials/classification.html',         script: '/js/demos/classification.js',         bootstrap: '_classificationBootstrap' },
  decision_tree:          { partial: '/partials/decision_tree.html',          script: '/js/demos/decision_tree.js',          bootstrap: '_decisionTreeBootstrap' },
  gradient_descent:       { partial: '/partials/gradient_descent.html',       script: '/js/demos/gradient_descent.js',       bootstrap: '_gradientDescentBootstrap' },
  regularized_regression: { partial: '/partials/regularized_regression.html', script: '/js/demos/regularized_regression.js', bootstrap: '_regularizedRegressionBootstrap' },
  kmeans:                 { partial: '/partials/kmeans.html',                 script: '/js/demos/kmeans.js',                 bootstrap: '_kmeansBootstrap' },
  anomaly_detection:      { partial: '/partials/anomaly_detection.html',      script: '/js/demos/anomaly_detection.js',      bootstrap: '_anomalyDetectionBootstrap' },
};

async function loadDemo(name) {
  if (loaded.has(name)) return;
  const { partial, script } = DEMOS[name];
  const html = await fetch(partial).then(r => r.text());
  content.insertAdjacentHTML('beforeend', html);
  if (script) await _loadScript(script);
  loaded.add(name);
}

// ── Nav routing ───────────────────────────────────────────────────────────────

async function activateDemo(name) {
  await loadDemo(name);
  document.querySelectorAll('#sidebar a').forEach(a => a.classList.remove('active'));
  document.querySelectorAll('.demo-section').forEach(s => s.classList.remove('active'));
  const sidebarLink = document.querySelector(`#sidebar a[data-demo="${name}"]`);
  if (sidebarLink) sidebarLink.classList.add('active');
  document.getElementById('demo-' + name)?.classList.add('active');
  const bootstrapFn = DEMOS[name]?.bootstrap;
  requestAnimationFrame(() => {
    if (bootstrapFn) window[bootstrapFn]?.();
  });
}

document.querySelectorAll('#sidebar a[data-demo]').forEach(link => {
  link.addEventListener('click', async e => {
    e.preventDefault();
    await activateDemo(e.currentTarget.dataset.demo);
  });
});

// Delegated listener for start-page demo cards
content.addEventListener('click', async e => {
  const card = e.target.closest('[data-demo]');
  if (!card) return;
  e.preventDefault();
  await activateDemo(card.dataset.demo);
});

// ── Init: load and show start page ───────────────────────────────────────────

(async () => {
  await loadDemo('start');
  const versionRaw = await fetch('/version.ini').then(r => r.text()).catch(() => '');
  const meta = Object.fromEntries(
    versionRaw.trim().split('\n')
      .map(l => l.split('=').map(s => s.trim()))
      .filter(([k]) => k)
  );
  const versionEl = document.getElementById('start-version');
  if (versionEl && meta.version)
    versionEl.textContent = 'v' + meta.version + (meta.date ? ' · ' + meta.date : '');
  document.querySelector('#sidebar a[data-demo="start"]')?.classList.add('active');
  document.getElementById('demo-start')?.classList.add('active');
})();
