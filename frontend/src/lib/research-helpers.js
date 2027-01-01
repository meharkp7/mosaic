export function isNum(v) { return typeof v === 'number' && Number.isFinite(v); }
export function fmt(v, digits = 2) { return isNum(v) ? v.toFixed(digits) : '—'; }
export function isPlainMap(v) { return v != null && typeof v === 'object' && !Array.isArray(v); }
export function unwrapMap(v) {
  if (!isPlainMap(v)) return null;
  for (const key of ['summary', 'results', 'data']) {
    if (isPlainMap(v[key]) && Object.keys(v).length <= 3) return v[key];
  }
  return v;
}
export function normalizeResearch(raw) {
  const empty = { unified: null, belief: null, identifiability: null, longSessions: null, causalIdentification: null, phase10: null, policyBenchmark: null, finalStage: null };
  if (!isPlainMap(raw)) return empty;
  const aggregatedKeys = ['unified', 'belief', 'identifiability', 'long_sessions', 'causal_identification', 'phase10'];
  if (!aggregatedKeys.some((k) => k in raw)) return { ...empty, unified: raw, belief: unwrapMap(raw.belief_quality) };
  const unified = isPlainMap(raw.unified) ? raw.unified : null;
  let belief = raw.belief ?? unified?.belief_quality ?? unified?.belief ?? null;
  if (isPlainMap(belief) && isPlainMap(belief.belief_quality)) belief = belief.belief_quality;
  return {
    unified,
    belief: unwrapMap(belief),
    identifiability: unwrapMap(raw.identifiability),
    longSessions: unwrapMap(raw.long_sessions),
    causalIdentification: unwrapMap(raw.causal_identification),
    phase10: unwrapMap(raw.phase10),
    policyBenchmark: isPlainMap(raw.policy_benchmark) ? raw.policy_benchmark : null,
    finalStage: unwrapMap(raw.final_stage),
  };
}
export function horizonRows(identifiability) {
  if (!isPlainMap(identifiability)) return { horizons: [], rows: [], topicRow: null };
  const horizonSet = new Set(); const rows = []; let topicRow = null;
  for (const [key, value] of Object.entries(identifiability)) {
    if (!isPlainMap(value)) continue;
    if (Array.isArray(value.per_topic_mae)) { topicRow = { key, ...value }; continue; }
    const cells = {};
    for (const [field, fieldValue] of Object.entries(value)) {
      const m = /^(mae|coverage)@(\d+)$/.exec(field);
      if (m && isNum(fieldValue)) { horizonSet.add(Number(m[2])); cells[m[2]] = { ...(cells[m[2]] || {}), [m[1]]: fieldValue }; }
    }
    if (Object.keys(cells).length) rows.push({ key, cells, raw: value });
  }
  return { horizons: [...horizonSet].sort((a, b) => a - b), rows, topicRow };
}
export function beliefRows(belief) {
  if (!isPlainMap(belief)) return [];
  return Object.entries(belief).filter(([, v]) => isPlainMap(v)).map(([key, v]) => ({
    key,
    pref: v.pref_error_mean ?? v.pref_mae_final ?? v.pref_mae_mid ?? v.pref_mae ?? v.pref_error,
    fatigue: v.fatigue_error_mean ?? v.fatigue_mae ?? v.fatigue_error,
    ess: v.ess_mean ?? v.ess, loglik: v.pred_loglik_mean ?? v.loglik, coverage: v.coverage,
  })).filter((r) => [r.pref, r.fatigue, r.ess, r.loglik, r.coverage].some(isNum));
}
export function longCheckpoints(v) {
  if (!isPlainMap(v)) return [];
  return Object.keys(v).filter((k) => /^\d+$/.test(k)).sort((a, b) => Number(a) - Number(b)).map((step) => ({ step, ...(isPlainMap(v[step]) ? v[step] : {}) }));
}
export function maxViolation(row) {
  if (!isPlainMap(row)) return null;
  if (Array.isArray(row.violation_rate)) { const n = row.violation_rate.filter(isNum); return n.length ? Math.max(...n) : null; }
  return isNum(row.violation_rate) ? row.violation_rate : null;
}
