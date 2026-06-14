// Shared helpers for demo scripts.
// Loaded once in index.html (before main.js), so the globals below are
// available to every demo IIFE. Kept as bare globals to match the project's
// existing global-based style (Plotly, registerDemo).

// Default Plotly config used by every chart: fill the container, no toolbar.
window.PLOTLY_CFG = { responsive: true, displayModeBar: false };

// POST a JSON body and return the parsed JSON response.
// Pass { signal } to make the request abortable.
window.postJSON = async function postJSON(url, body, { signal } = {}) {
  const res = await fetch(url, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body ?? {}),
    signal,
  });
  return res.json();
};

// GET a URL and return the parsed JSON response.
window.getJSON = async function getJSON(url) {
  const res = await fetch(url);
  return res.json();
};
