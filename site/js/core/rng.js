// Tiny seeded RNG for synthetic datasets. Deterministic across reloads and
// good enough for teaching visuals (not for numerics or cryptography). Uses
// mulberry32 for the uniform stream and Box-Muller for gaussians. Does NOT
// reproduce numpy's PCG64 / ziggurat draws — synthetic demos that regenerate
// data client-side look equivalent to, but not byte-identical to, the old API.

window.makeRng = function makeRng(seed) {
  let s = seed >>> 0;
  const next = () => {                       // uniform [0, 1)
    s = (s + 0x6D2B79F5) | 0;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  let spare = null;
  return {
    uniform: (a = 0, b = 1) => a + (b - a) * next(),
    normal: (mu = 0, sd = 1) => {            // Box-Muller with cached spare
      if (spare !== null) { const v = spare; spare = null; return mu + sd * v; }
      let u1 = 0;
      while (u1 === 0) u1 = next();
      const u2 = next();
      const mag = Math.sqrt(-2 * Math.log(u1));
      spare = mag * Math.sin(2 * Math.PI * u2);
      return mu + sd * mag * Math.cos(2 * Math.PI * u2);
    },
    shuffle: (arr) => {                       // Fisher-Yates, in place
      for (let i = arr.length - 1; i > 0; i--) {
        const j = Math.floor(next() * (i + 1));
        [arr[i], arr[j]] = [arr[j], arr[i]];
      }
      return arr;
    },
  };
};
