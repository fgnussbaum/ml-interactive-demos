// ── Demo manifest ─────────────────────────────────────────────────────────────
// Single source of truth for the app. Adding a demo means adding the 4 demo files
// (partial/css/js/backend) and one line here — nothing else in this file or in
// index.html changes. Paths are derived by convention from the id:
//   partial → /partials/<id>.html   script → /js/demos/<id>.js   css → /css/<id>.css
// `start` is the landing page (no script). Each demo script self-registers its
// optional bootstrap via registerDemo(); scripts without one need no entry there.

const NAV = [
  { category: 'Regression', open: true, demos: [
    ['regression', 'Loss Functions'],
    ['gradient_descent', 'Gradient Descent'],
    ['overfitting', 'Under- & Overfitting'],
    ['regularized_regression', 'Regularization'],
  ] },
  { category: 'Classification', open: false, demos: [
    ['classification', 'Treshold & Metrics'],
    ['decision_tree', 'Decision Trees'],
    ['neural_network', 'Neural Networks'],
    ['classification_game', 'Classification Game'],
  ] },
  { category: 'Unsupervised', open: false, demos: [
    ['kmeans', 'K-Means Clustering'],
    ['anomaly_detection', 'Anomaly Detection'],
  ] },
  { category: 'Explainability', open: false, demos: [
    ['shapley', 'Shapley Values'],
  ] },
];

// Demo scripts register their bootstrap here as they load.
const _bootstraps = {};
window.registerDemo = (name, { bootstrap } = {}) => { _bootstraps[name] = bootstrap; };

// ── Asset loaders ─────────────────────────────────────────────────────────────

function _loadScript(src) {
  return new Promise((resolve, reject) => {
    const el = document.createElement('script');
    el.src = src;
    el.onload = resolve;
    el.onerror = reject;
    document.head.appendChild(el);
  });
}

// Plotly is large (~1.3 MB cartesian bundle) and used by nearly every demo, but not
// by the start page. We vendor the "cartesian" partial build, which covers every
// trace type the demos use (scatter/bar/heatmap/histogram/contour/box) at ~30% the
// size of the full bundle. Load it once, lazily, before the first demo script runs —
// that script may touch Plotly at load time (e.g. regression) or in its bootstrap, so
// we always resolve this before injecting it. The promise is memoized.
let _plotlyPromise = null;
function _loadPlotly() {
  if (!_plotlyPromise) _plotlyPromise = _loadScript('js/lib/plotly-cartesian-2.35.0.min.js');
  return _plotlyPromise;
}

const _cssLoaded = new Set();
function _loadCss(href) {
  if (_cssLoaded.has(href)) return Promise.resolve();
  _cssLoaded.add(href);
  return new Promise(resolve => {
    const link = document.createElement('link');
    link.rel = 'stylesheet';
    link.href = href;
    link.onload = resolve;
    link.onerror = resolve;  // missing CSS shouldn't block the demo
    document.head.appendChild(link);
  });
}

// ── Sidebar: render from manifest ─────────────────────────────────────────────

const sidebar = document.getElementById('sidebar');

// Persisted <details> open/closed state, keyed by category. Falls back to the
// manifest `open` default when a category has never been toggled.
const NAV_STATE_KEY = 'nav-open-state';
const _navState = (() => {
  try { return JSON.parse(localStorage.getItem(NAV_STATE_KEY)) || {}; }
  catch { return {}; }
})();

sidebar.innerHTML =
  '<a href="#" data-demo="start" class="sidebar-title">ML Demos</a><ul>' +
  NAV.map(({ category, open, demos }) => {
    const isOpen = category in _navState ? _navState[category] : open;
    return `<li><details data-cat="${category}"${isOpen ? ' open' : ''}><summary>${category}</summary><ul>` +
      demos.map(([id, label]) => `<li><a href="#" data-demo="${id}">${label}</a></li>`).join('') +
      '</ul></details></li>';
  }).join('') +
  '</ul>';

// Persist group open/closed state across reloads. `toggle` fires per <details>.
sidebar.addEventListener('toggle', e => {
  const cat = e.target.dataset?.cat;
  if (!cat) return;
  _navState[cat] = e.target.open;
  try { localStorage.setItem(NAV_STATE_KEY, JSON.stringify(_navState)); } catch { /* ignore */ }
}, true);  // capture: toggle does not bubble

// ── Sidebar toggle ────────────────────────────────────────────────────────────

const toggleBtn = document.getElementById('sidebar-toggle');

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

async function loadDemo(name) {
  if (loaded.has(name)) return;
  await _loadCss(`css/${name}.css`);
  const html = await fetch(`partials/${name}.html`).then(r => r.text());
  content.insertAdjacentHTML('beforeend', html);
  if (name !== 'start' && name !== 'about') {
    await _loadPlotly();  // demo scripts assume Plotly is already global
    await _loadScript(`js/demos/${name}.js`);
  }
  loaded.add(name);
}

// ── Nav routing ───────────────────────────────────────────────────────────────

// The URL hash is the source of truth for which demo is shown, so every demo is
// linkable/bookmarkable (e.g. `…/#regression`) and back/forward works. `start` is
// the no-hash default. Unknown hashes fall back to start rather than 404-ing.
const VALID_DEMOS = new Set(['start', 'about', ...NAV.flatMap(c => c.demos.map(([id]) => id))]);
const demoFromHash = () => {
  const h = decodeURIComponent(location.hash.slice(1));
  return VALID_DEMOS.has(h) ? h : 'start';
};

async function activateDemo(name) {
  await loadDemo(name);
  document.querySelectorAll('#sidebar a').forEach(a => a.classList.remove('active'));
  document.querySelectorAll('.demo-section').forEach(s => s.classList.remove('active'));
  const sidebarLink = document.querySelector(`#sidebar a[data-demo="${name}"]`);
  if (sidebarLink) sidebarLink.classList.add('active');
  document.getElementById('demo-' + name)?.classList.add('active');
  const bootstrapFn = _bootstraps[name];
  requestAnimationFrame(() => bootstrapFn?.());
}

// Delegated nav clicks — covers sidebar links and start-page demo cards. Clicks
// only set the hash; `hashchange` below does the actual activation, so manual URL
// edits, bookmarks, and back/forward all flow through one code path.
document.body.addEventListener('click', e => {
  const link = e.target.closest('[data-demo]');
  if (!link) return;
  e.preventDefault();
  const name = link.dataset.demo;
  if (demoFromHash() === name) activateDemo(name);  // re-click of active tab: no hashchange fires
  else location.hash = name;
});

window.addEventListener('hashchange', () => activateDemo(demoFromHash()));

// ── Init: populate start page, then activate whatever the URL hash points to ───

(async () => {
  // The start page is always loaded (cheap) so its version banner is ready whenever
  // the user lands on it, regardless of the initial hash target.
  await loadDemo('start');
  const versionRaw = await fetch('version.ini').then(r => r.text()).catch(() => '');
  const meta = Object.fromEntries(
    versionRaw.trim().split('\n')
      .map(l => l.split('=').map(s => s.trim()))
      .filter(([k]) => k)
  );
  const versionEl = document.getElementById('start-version');
  if (versionEl && meta.version)
    versionEl.textContent = 'v' + meta.version + (meta.date ? ' · ' + meta.date : '');
  // Impressum link is personal to the live deployment; shown only when version.ini
  // opts in with impressum = true (default off, e.g. for the public repo).
  const impressumEl = document.getElementById('start-impressum');
  if (impressumEl) impressumEl.hidden = meta.impressum !== 'true';
  await activateDemo(demoFromHash());  // deep-link target, or start when no/unknown hash
  // Prefetch Plotly in the background now that the start page is visible, so it's
  // usually warm by the time the user opens a demo. Failure here is harmless —
  // loadDemo() awaits the same memoized promise and surfaces real errors.
  _loadPlotly().catch(() => {});
})();
