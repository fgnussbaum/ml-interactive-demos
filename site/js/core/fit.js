// Shared line-fitting primitives (client-side ports of backend/solvers).
// Loaded once in index.html (like demo-utils), so these globals are available
// to every demo IIFE. Each returns { slope, intercept, residuals }, matching
// the old /api response shape, or null for fewer than 2 points.

// Ordinary least squares: minimize Σ rᵢ². Closed-form simple linear regression,
// the exact least-squares line (matches the backend's lstsq on the [x, 1] design).
window.lineOLS = function lineOLS(xs, ys) {
  const n = xs.length;
  if (n < 2) return null;
  let sx = 0, sy = 0;
  for (let i = 0; i < n; i++) { sx += xs[i]; sy += ys[i]; }
  const mx = sx / n, my = sy / n;
  let sxx = 0, sxy = 0;
  for (let i = 0; i < n; i++) {
    const dx = xs[i] - mx;
    sxx += dx * dx;
    sxy += dx * (ys[i] - my);
  }
  const slope = sxx === 0 ? 0 : sxy / sxx;
  const intercept = my - slope * mx;
  return { slope, intercept, residuals: xs.map((x, i) => ys[i] - (slope * x + intercept)) };
};

// Least absolute deviations (L1 / LAD): minimize Σ|rᵢ|. The optimum always
// passes through two data points (LP vertex property), so enumerate all C(n,2)
// candidate lines and keep the minimum-loss one. O(n²); fine for canvas-scale n.
window.lineLAD = function lineLAD(xs, ys) {
  const n = xs.length;
  if (n < 2) return null;
  let bestLoss = Infinity, bestM = 0, bestB = 0;
  for (let i = 0; i < n; i++) {
    for (let j = i + 1; j < n; j++) {
      const dx = xs[j] - xs[i];
      if (dx === 0) continue;
      const m = (ys[j] - ys[i]) / dx;
      const b = ys[i] - m * xs[i];
      let loss = 0;
      for (let k = 0; k < n; k++) loss += Math.abs(ys[k] - (m * xs[k] + b));
      if (loss < bestLoss) { bestLoss = loss; bestM = m; bestB = b; }
    }
  }
  return { slope: bestM, intercept: bestB, residuals: xs.map((x, i) => ys[i] - (bestM * x + bestB)) };
};
