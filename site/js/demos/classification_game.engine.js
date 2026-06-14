// Pure game logic for the classification game — the client-side port of the
// backend's flow.py + guards.py + engine.py derivations + quips.py. No DOM, no
// Plotly: it consumes the committed data (site/data/classification_game.json)
// and returns the exact response shapes the old /api/classification_game/*
// endpoints did, so the UI in classification_game.js only swaps fetch → CG.*.
//
// Exposed as window.CG (browser) / globalThis.CG (node, for headless tests).
(function (global) {
  let DATA = null;

  const D  = () => DATA;
  const MODELS = () => DATA.config.models;
  const TRAPS  = () => DATA.config.traps;
  const NODES  = () => DATA.graph.nodes;
  const results = ds => DATA.results[ds];
  const posIdx  = ds => DATA.results[ds].positive_idx;
  const dsMeta  = ds => DATA.datasets.find(d => d.id === ds) || {};
  const excludedFor = ds => new Set(dsMeta(ds).exclude_models || []);

  const PHASE2_COST = new Set(['tree_balanced', 'rf_balanced']);

  // ── Guards (port of guards.py + the two MODELS-dependent guards in flow.py) ──
  // The web game always enables every metric, so has_cost_metric / has_f1_metric
  // and the "cost in metrics" clauses are constant-true.
  const G = {
    always:               () => true,
    has_baseline:         s => s.trained.includes('baseline'),
    has_stump:            s => s.trained.includes('stump'),
    has_tree_d4:          s => s.trained.includes('tree_d4'),
    has_rf:               s => s.trained.includes('random_forest'),
    has_knn:              s => s.trained.includes('knn'),
    has_logreg:           s => s.trained.includes('logreg'),
    has_logreg_balanced:  s => s.trained.includes('logreg_balanced'),
    has_all_other_models: s => ['knn', 'logreg', 'logreg_balanced'].every(m => s.trained.includes(m)),
    has_other_family:     s => ['knn', 'logreg', 'logreg_balanced', 'mlp'].some(m => s.trained.includes(m)),
    has_cost_metric:      () => true,
    has_f1_metric:        () => true,
    has_any_trained:      s => s.trained.length > 0,
    has_eda_feature:      s => !!s.eda_feature_inspected,
    has_cost_aware:       s => s.trained.includes('rf_balanced'),
    has_tuned_threshold:  s => Object.values(s.thresholds || {}).some(v => Math.abs(v - 0.5) > 1e-9),
    has_any_remedy:       s => (
      ['tree_balanced', 'rf_balanced', 'knn', 'logreg', 'logreg_balanced'].some(m => s.trained.includes(m)) ||
      Object.values(s.thresholds || {}).some(v => Math.abs(v - 0.5) > 1e-9)
    ),
    phase2_unlocked:      s => s.trained.includes('random_forest'),
    current_has_proba:    s => !!s.model_config.model_id && !!MODELS()[s.model_config.model_id]?.has_proba,
    can_sweep:            s => !!s.model_config.model_id && !!MODELS()[s.model_config.model_id]?.has_proba,
  };

  const _trap = id => ({ new_state: null, trap: { id, message: TRAPS()[id].message } });

  // ── Transition resolvers (port of apply_train / apply_explore) ──────────────
  function applyTrain(state, modelId) {
    if (state.trained.includes(modelId)) {                 // refocus, no training
      return {
        new_state: { ...state, model_config: { model_id: modelId, threshold: state.thresholds[modelId] ?? 0.5 } },
        trap: null,
      };
    }
    const node = NODES()[state.node_id];
    if (!node) throw new Error('Unknown node_id: ' + state.node_id);
    const match = node.train_transitions.find(t => t.target === modelId);
    if (!match) return _trap('skip_complexity');
    if (match.to === 'TRAP') return _trap(match.trap);
    if (!G[match.guard](state)) return _trap(match.trap || 'skip_complexity');
    return {
      new_state: { ...state, node_id: match.to, trained: [...state.trained, modelId], model_config: { model_id: modelId, threshold: 0.5 } },
      trap: null,
    };
  }

  function applyExplore(state, target) {
    const node = NODES()[state.node_id];
    if (!node) throw new Error('Unknown node_id: ' + state.node_id);
    const match = node.nav_transitions.find(n => n.target === target);
    if (!match) return _trap('skip_complexity');
    if (!G[match.guard](state)) return _trap(match.trap || 'skip_complexity');
    return { new_state: { ...state, node_id: target }, trap: null };
  }

  // ── Action affordances (port of the router's helper functions) ──────────────
  function availableTrains(state) {
    const node = NODES()[state.node_id];
    if (!node) return [];
    const excl = excludedFor(state.dataset);
    return node.train_transitions
      .filter(t => !excl.has(t.target) && !state.trained.includes(t.target) && t.to !== 'TRAP' && G[t.guard](state))
      .map(t => t.target);
  }
  function trapTrains(state) {
    const node = NODES()[state.node_id];
    if (!node) return [];
    const excl = excludedFor(state.dataset);
    return node.train_transitions
      .filter(t => !excl.has(t.target) && t.offer && !state.trained.includes(t.target) && (t.to === 'TRAP' || !G[t.guard](state)))
      .map(t => t.target);
  }
  function availableExplores(state) {
    const node = NODES()[state.node_id];
    if (!node) return [];
    return node.nav_transitions.filter(n => G[n.guard](state)).map(n => ({ target: n.target, label: n.label }));
  }

  // ── Metrics from a confusion matrix (port of engine.py derivations) ─────────
  // Matches accuracy_score, f1_score(average="macro", zero_division=0), and the
  // FN/FP business cost. cm[i][j] = count(true=i, pred=j).
  function metricsFromCm(cm, positive, costFn, costFp) {
    const n = cm.length;
    let total = 0, correct = 0;
    for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) { total += cm[i][j]; if (i === j) correct += cm[i][j]; }
    const accuracy = total ? correct / total : 0;

    let f1sum = 0;
    for (let i = 0; i < n; i++) {
      let row = 0, col = 0;
      for (let j = 0; j < n; j++) { row += cm[i][j]; col += cm[j][i]; }
      const tp = cm[i][i];
      const prec = col ? tp / col : 0;
      const rec = row ? tp / row : 0;
      f1sum += (prec + rec) ? 2 * prec * rec / (prec + rec) : 0;
    }
    const macro_f1 = f1sum / n;

    const pos = new Set(positive);
    let fn = 0, fp = 0;
    for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) {
      const trueEv = pos.has(i), predEv = pos.has(j);
      if (trueEv && !predEv) fn += cm[i][j];
      else if (!trueEv && predEv) fp += cm[i][j];
    }
    const real_cost = total ? (fn * costFn + fp * costFp) / total : 0;
    return { accuracy, macro_f1, real_cost };
  }

  // CV confusion matrix for a trained model (KNN keyed by its tuned k).
  function modelCvCm(ds, modelId, knnK) {
    if (modelId === 'knn') {
      const kc = results(ds).kcurve;
      return (kc.find(r => r.k === knnK) || kc.find(r => r.k === 5)).cv_cm;
    }
    return results(ds).models[modelId].cv_cm;
  }

  function modelResult(state, modelId) {
    const ds = state.dataset;
    const cm = modelCvCm(ds, modelId, state.knn_k);
    const m = metricsFromCm(cm, posIdx(ds), state.eval_config.cost_fn, state.eval_config.cost_fp);
    return { model_id: modelId, label: MODELS()[modelId].label, accuracy: m.accuracy, macro_f1: m.macro_f1, real_cost: m.real_cost, cm };
  }

  // ── Quips (port of quips.py) ────────────────────────────────────────────────
  function quipFlags(prevTrained, newModel, showCost) {
    return {
      trap_fired: false,
      is_first: prevTrained.length === 0,
      is_cost_lever: showCost && PHASE2_COST.has(newModel) && !prevTrained.some(m => PHASE2_COST.has(m)),
      is_threshold_lever: false,
      show_cost: showCost,
    };
  }
  function routeBucket(prev, curr, flags, showCost) {
    const { f1_large, f1_small } = DATA.graph.quip_config;
    if (flags.trap_fired) return 'trap';
    if (flags.is_threshold_lever) return 'threshold_lever';
    if (flags.is_cost_lever) return 'cost_lever';
    if (flags.is_first) return 'baseline_first';
    if (!curr) return 'rose_small';
    const delta = prev ? curr.macro_f1 - prev.macro_f1 : curr.macro_f1;
    if (delta >= f1_large) return (showCost && prev && curr.real_cost > prev.real_cost) ? 'rose_large_mixed' : 'rose_large';
    if (delta >= f1_small) return (showCost && prev && curr.real_cost > prev.real_cost) ? 'rose_small_mixed' : 'rose_small';
    if (delta > -f1_small) return (showCost && prev && curr.real_cost < prev.real_cost) ? 'flat_cost_down' : 'flat';
    return 'fell';
  }
  function prefixLine(label, prev, curr, showCost) {
    if (!prev) {
      const parts = [`Acc ${(curr.accuracy * 100).toFixed(0)}%`, `F1 ${(curr.macro_f1 * 100).toFixed(0)}%`];
      if (showCost) parts.push(`Cost ${curr.real_cost.toFixed(0)}`);
      return `${label}: ${parts.join(', ')}`;
    }
    const dAcc = (curr.accuracy - prev.accuracy) * 100;
    const dF1  = (curr.macro_f1 - prev.macro_f1) * 100;
    const prevCost = Math.abs(prev.real_cost) > 1e-6 ? prev.real_cost : 1e-6;
    const dCost = (curr.real_cost - prev.real_cost) / Math.abs(prevCost) * 100;
    const sgn = v => `${v >= 0 ? '+' : ''}${v.toFixed(0)}`;
    const parts = [`Acc ${sgn(dAcc)}%`, `F1 ${sgn(dF1)}%`];
    if (showCost) parts.push(`Cost ${sgn(dCost)}%`);
    return `${label}: ${parts.join(', ')}`;
  }
  function pickQuip(ds, prevTrained, newModel, prev, curr) {
    const showCost = !!dsMeta(ds).show_cost;
    const flags = quipFlags(prevTrained, newModel, showCost);
    const bucket = routeBucket(prev, curr, flags, showCost);
    const variants = (DATA.quips[ds] || {})[bucket];
    if (!variants || !variants.length) return '';
    const quip = variants[Math.floor(Math.random() * variants.length)];
    if (flags.trap_fired || !curr) return quip;
    return `${prefixLine(MODELS()[newModel].label, prev, curr, showCost)}  ${quip}`;
  }

  // ── Scoring (port of compute_score) ─────────────────────────────────────────
  function computeScore(state, trapsHit) {
    const sc = DATA.graph.scoring;
    const milestones = sc.milestones.map(m => ({ id: m.id, label: m.label, points: m.points, achieved: G[m.guard](state) }));
    const achieved = milestones.reduce((s, m) => s + (m.achieved ? m.points : 0), 0);
    const penalty = sc.trap_penalty * Math.max(0, trapsHit);
    const score = Math.max(sc.clamp_min, Math.min(sc.clamp_max, achieved - penalty));
    return { score, milestones, trap_penalty_total: penalty };
  }

  // ── Response builders ───────────────────────────────────────────────────────
  const _ok = (newState, result, quip) => ({
    new_state: newState,
    result: result,
    available_trains: availableTrains(newState),
    trap_trains: trapTrains(newState),
    available_explores: availableExplores(newState),
    trap: null,
    quip: quip || '',
  });
  const _blocked = (state, trap) => ({
    new_state: state,
    result: null,
    available_trains: availableTrains(state),
    trap_trains: trapTrains(state),
    available_explores: availableExplores(state),
    trap: { id: trap.id, message: trap.message },
  });

  const _nearestSweep = (sweep, t) => sweep.reduce((a, b) => Math.abs(b.t - t) < Math.abs(a.t - t) ? b : a);

  // ── Public API (mirrors the old endpoints) ──────────────────────────────────
  const CG = {
    load(data) { DATA = data; },
    datasets() { return DATA.datasets; },
    config() { return DATA.config; },
    eda(id) { return DATA.eda[id]; },

    init(dataset, costFn, costFp) {
      const state = {
        dataset, node_id: 'start', trained: [],
        model_config: { model_id: '', threshold: 0.5 },
        eval_config: { cost_fn: costFn, cost_fp: costFp },
        thresholds: {}, knn_k: 5, shipped_with: null,
        eda_feature_inspected: false,
      };
      return _ok(state, null, '');
    },

    action(state, act) {
      if (act.type === 'explore') {
        const tr = applyExplore(state, act.target);
        if (tr.trap) return _blocked(state, tr.trap);
        return _ok(tr.new_state, null, '');
      }
      const modelId = act.model_id;
      const wasTrained = state.trained.includes(modelId);
      const prevMid = state.model_config.model_id;
      const tr = applyTrain(state, modelId);
      if (tr.trap) return _blocked(state, tr.trap);
      const ns = tr.new_state;
      const result = modelResult(ns, modelId);
      let quip = '';
      if (!wasTrained) {
        const prev = (prevMid && state.trained.includes(prevMid)) ? modelResult(state, prevMid) : null;
        quip = pickQuip(state.dataset, state.trained, modelId, prev, result);
      }
      return _ok(ns, result, quip);
    },

    sweep(state, modelId) {
      const ds = state.dataset;
      const block = results(ds).models[modelId];
      if (!block || !block.sweep) return { rows: [], best_t: 0.5 };
      const p = posIdx(ds), { cost_fn, cost_fp } = state.eval_config;
      const rows = block.sweep.map(r => {
        const m = metricsFromCm(r.cm, p, cost_fn, cost_fp);
        return { threshold: r.t, cost: m.real_cost, f1: m.macro_f1, accuracy: m.accuracy, cm: r.cm };
      });
      const best_t = rows.reduce((a, b) => b.cost < a.cost ? b : a).threshold;
      return { rows, best_t };
    },

    kcurve(state) {
      const ds = state.dataset;
      const p = posIdx(ds), { cost_fn, cost_fp } = state.eval_config;
      const rows = results(ds).kcurve.map(r => {
        const m = metricsFromCm(r.cv_cm, p, cost_fn, cost_fp);
        return { k: r.k, cost: m.real_cost, f1: m.macro_f1, accuracy: m.accuracy, cm: r.cv_cm };
      });
      const best_k = rows.reduce((a, b) => b.cost < a.cost ? b : a).k;
      return { rows, best_k };
    },

    ship(state, trapsHit) {
      const ds = state.dataset;
      const modelId = state.model_config.model_id;
      const threshold = state.thresholds[modelId] ?? 0.5;
      const p = posIdx(ds), { cost_fn, cost_fp } = state.eval_config;

      let testCm, cvCm;
      if (modelId === 'knn') {
        const kc = results(ds).kcurve;
        const row = kc.find(r => r.k === state.knn_k) || kc.find(r => r.k === 5);
        testCm = row.test_cm; cvCm = row.cv_cm;
      } else {
        const block = results(ds).models[modelId];
        if (block.sweep && Math.abs(threshold - 0.5) > 1e-9) {
          const row = _nearestSweep(block.sweep, threshold);
          testCm = row.test_cm; cvCm = row.cm;
        } else {
          testCm = block.test_cm; cvCm = block.cv_cm;
        }
      }
      const tm = metricsFromCm(testCm, p, cost_fn, cost_fp);
      const cv = metricsFromCm(cvCm, p, cost_fn, cost_fp);
      const breakdown = computeScore(state, trapsHit);
      return {
        model_id: modelId, model_label: MODELS()[modelId].label, threshold,
        test_cost: tm.real_cost, test_accuracy: tm.accuracy, test_f1: tm.macro_f1,
        cv_cost: cv.real_cost,
        score: breakdown.score, milestones: breakdown.milestones,
        trap_penalty_total: breakdown.trap_penalty_total, traps_hit: trapsHit,
      };
    },
  };

  global.CG = CG;
})(typeof window !== 'undefined' ? window : globalThis);
