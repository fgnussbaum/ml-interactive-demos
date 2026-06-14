// Shared clustering / classification metrics (client-side).
// Loaded once in index.html; globals available to every demo IIFE.

// Mean silhouette score for a 2-D (or n-D) point set with integer cluster
// labels. Matches sklearn.metrics.silhouette_score: a point in a singleton
// cluster contributes 0; returns null for fewer than 2 distinct clusters.
// O(n^2) in the number of points — fine for canvas-scale data.
window.silhouetteScore = function silhouetteScore(X, labels) {
  const n = X.length;
  const clusters = {};
  for (let i = 0; i < n; i++) (clusters[labels[i]] ||= []).push(i);
  const labelSet = Object.keys(clusters).map(Number);
  if (labelSet.length < 2) return null;

  const dist = (a, b) => {
    let s = 0;
    for (let d = 0; d < X[a].length; d++) { const t = X[a][d] - X[b][d]; s += t * t; }
    return Math.sqrt(s);
  };

  let total = 0;
  for (let i = 0; i < n; i++) {
    const own = clusters[labels[i]];
    if (own.length <= 1) continue;                 // singleton → silhouette 0
    let a = 0;
    for (const j of own) if (j !== i) a += dist(i, j);
    a /= own.length - 1;
    let b = Infinity;
    for (const lab of labelSet) {
      if (lab === labels[i]) continue;
      const other = clusters[lab];
      let mean = 0;
      for (const j of other) mean += dist(i, j);
      mean /= other.length;
      if (mean < b) b = mean;
    }
    total += (b - a) / Math.max(a, b);
  }
  return total / n;
};
