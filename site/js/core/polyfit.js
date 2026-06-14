// Least-squares polynomial fitting, client-side port of numpy.polyfit/polyval.
// Coefficients are highest-degree-first (numpy order). The Vandermonde columns
// are scaled by their L2 norms before a Householder-QR least-squares solve;
// QR keeps high-degree fits well-behaved (conditioning ~ cond(A), versus the
// squared conditioning of normal equations).

// Solve min ||A x - b|| for A (n x m) via column-pivoted Householder QR. The
// pivoting makes it rank-revealing: directions whose pivot is negligible versus
// the largest are truncated (numpy.polyfit's rcond), so ill-conditioned or
// underdetermined (n < m) high-degree fits stay bounded instead of exploding.
function _lstsqQR(A, b, n, m) {
  A = A.map(r => r.slice());
  b = b.slice();
  const perm = Array.from({ length: m }, (_, i) => i);
  const colnorm = new Array(m).fill(0);
  for (let j = 0; j < m; j++) { let s = 0; for (let i = 0; i < n; i++) s += A[i][j] * A[i][j]; colnorm[j] = s; }

  const steps = Math.min(n, m);
  const Rdiag = new Array(steps).fill(0);
  let maxPiv = 0;
  for (let k = 0; k < steps; k++) {
    let p = k;                                   // pivot: largest trailing column
    for (let j = k + 1; j < m; j++) if (colnorm[j] > colnorm[p]) p = j;
    if (p !== k) {
      for (let i = 0; i < n; i++) { const t = A[i][k]; A[i][k] = A[i][p]; A[i][p] = t; }
      colnorm[p] = colnorm[k];
      const tp = perm[k]; perm[k] = perm[p]; perm[p] = tp;
    }
    let normx = 0;
    for (let i = k; i < n; i++) normx += A[i][k] * A[i][k];
    normx = Math.sqrt(normx);
    if (normx === 0) { Rdiag[k] = 0; continue; }
    const alpha = A[k][k] >= 0 ? -normx : normx;
    const v = new Array(n).fill(0);
    v[k] = A[k][k] - alpha;
    for (let i = k + 1; i < n; i++) v[i] = A[i][k];
    let vn2 = 0;
    for (let i = k; i < n; i++) vn2 += v[i] * v[i];
    if (vn2 === 0) { Rdiag[k] = alpha; continue; }
    for (let j = k; j < m; j++) {
      let dot = 0;
      for (let i = k; i < n; i++) dot += v[i] * A[i][j];
      const f = 2 * dot / vn2;
      for (let i = k; i < n; i++) A[i][j] -= f * v[i];
    }
    let db = 0;
    for (let i = k; i < n; i++) db += v[i] * b[i];
    const fb = 2 * db / vn2;
    for (let i = k; i < n; i++) b[i] -= fb * v[i];
    Rdiag[k] = A[k][k];
    maxPiv = Math.max(maxPiv, Math.abs(A[k][k]));
    for (let j = k + 1; j < m; j++) { let s = 0; for (let i = k + 1; i < n; i++) s += A[i][j] * A[i][j]; colnorm[j] = s; }
  }

  // Pivoted diagonals are non-increasing in magnitude; truncate at the first
  // one that falls below the rank tolerance.
  const tol = maxPiv * Math.max(n, m) * 2.220446049250313e-16;
  let rank = 0;
  while (rank < steps && Math.abs(Rdiag[rank]) > tol) rank++;

  const xp = new Array(m).fill(0);
  for (let i = rank - 1; i >= 0; i--) {
    let s = b[i];
    for (let j = i + 1; j < rank; j++) s -= A[i][j] * xp[j];
    xp[i] = s / A[i][i];
  }
  const x = new Array(m).fill(0);
  for (let i = 0; i < m; i++) x[perm[i]] = xp[i];
  return x;
}

// Fit a degree-`deg` polynomial to (xs, ys). Returns coeffs highest-degree-first.
window.polyfit = function polyfit(xs, ys, deg) {
  const n = xs.length, m = deg + 1;
  const A = new Array(n);
  for (let i = 0; i < n; i++) {
    const row = new Array(m);
    let p = 1;
    for (let j = m - 1; j >= 0; j--) { row[j] = p; p *= xs[i]; }
    A[i] = row;
  }
  const scale = new Array(m).fill(0);
  for (let j = 0; j < m; j++) {
    let s = 0;
    for (let i = 0; i < n; i++) s += A[i][j] * A[i][j];
    scale[j] = Math.sqrt(s) || 1;
    for (let i = 0; i < n; i++) A[i][j] /= scale[j];
  }
  const cp = _lstsqQR(A, ys, n, m);
  return cp.map((v, j) => v / scale[j]);
};

// Evaluate a polynomial (coeffs highest-degree-first) at x (number or array).
window.polyval = function polyval(coeffs, x) {
  const ev = (xi) => { let r = 0; for (let k = 0; k < coeffs.length; k++) r = r * xi + coeffs[k]; return r; };
  return Array.isArray(x) ? x.map(ev) : ev(x);
};
