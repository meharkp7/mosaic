import { test } from 'node:test';
import assert from 'node:assert/strict';
import {
  isNum,
  fmt,
  unwrapMap,
  normalizeResearch,
  horizonRows,
  beliefRows,
  longCheckpoints,
  maxViolation,
} from '../src/lib/research-helpers.js';

test('isNum/fmt: finite numbers only, em-dash fallback', () => {
  assert.equal(isNum(1.5), true);
  assert.equal(isNum(NaN), false);
  assert.equal(isNum('1'), false);
  assert.equal(fmt(1.234), '1.23');
  assert.equal(fmt(null), '—');
  assert.equal(fmt(undefined, 3), '—');
});

test('unwrapMap: unwraps summary/results/data wrappers, passes plain maps through', () => {
  assert.deepEqual(unwrapMap({ results: { a: 1 } }), { a: 1 });
  assert.deepEqual(unwrapMap({ a: 1, b: 2 }), { a: 1, b: 2 });
  assert.equal(unwrapMap(null), null);
  assert.equal(unwrapMap([1, 2]), null);
});

test('normalizeResearch: null and non-map input give the empty shape', () => {
  const empty = normalizeResearch(null);
  assert.equal(empty.unified, null);
  assert.equal(empty.policyBenchmark, null);
  assert.equal(normalizeResearch(42).longSessions, null);
});

test('normalizeResearch: legacy unified-direct shape maps belief_quality', () => {
  const out = normalizeResearch({ results: {}, belief_quality: { B2: { pref_mae: 0.1 } } });
  assert.ok(out.unified);
  assert.deepEqual(out.belief, { B2: { pref_mae: 0.1 } });
});

test('normalizeResearch: aggregated shape keeps sections and policy benchmark', () => {
  const out = normalizeResearch({
    unified: { results: { B2_heterogeneous: {} } },
    identifiability: { summary: { m: { 'mae@12': 0.3 } } },
    long_sessions: { B2: { 25: { eng: 1 } } },
    policy_benchmark: { rows: [{ scenario: 'B2_heterogeneous' }] },
    phase10: { headline_table: [] },
  });
  assert.equal(out.unified.results.B2_heterogeneous !== undefined, true);
  assert.deepEqual(out.longSessions, { B2: { 25: { eng: 1 } } });
  assert.equal(out.policyBenchmark.rows.length, 1);
  assert.equal(out.phase10.headline_table.length, 0);
});

test('horizonRows: parses mae@h/coverage@h cells and separates per-topic rows', () => {
  const { horizons, rows, topicRow } = horizonRows({
    est_a: { 'mae@6': 0.4, 'coverage@6': 0.9, 'mae@12': 0.3, 'coverage@12': 0.8 },
    est_b: { per_topic_mae: [0.1, 0.2], note: 'topics' },
    junk: { unrelated: 1 },
  });
  assert.deepEqual(horizons, [6, 12]);
  assert.equal(rows.length, 1);
  assert.equal(rows[0].cells['12'].mae, 0.3);
  assert.equal(topicRow.key, 'est_b');
  assert.deepEqual(horizonRows(null), { horizons: [], rows: [], topicRow: null });
});

test('beliefRows: accepts the artefact field spellings, drops empty rows', () => {
  const rows = beliefRows({
    B2_particle: { pref_error_mean: 0.11, fatigue_mae: 0.05, ess: 40, coverage: 0.2 },
    B2_dirichlet: { pref_mae_final: 0.09, pred_loglik_mean: -1.2 },
    empty: { nothing: true },
  });
  assert.equal(rows.length, 2);
  assert.equal(rows[0].pref, 0.11);
  assert.equal(rows[1].loglik, -1.2);
  assert.deepEqual(beliefRows(null), []);
});

test('longCheckpoints: numeric step keys in numeric (not lexical) order', () => {
  const rows = longCheckpoints({ 100: { a: 1 }, 25: { a: 2 }, 9: { a: 3 }, label: { a: 4 } });
  assert.deepEqual(rows.map((r) => r.step), ['9', '25', '100']);
  assert.deepEqual(longCheckpoints('nope'), []);
});

test('maxViolation: array, scalar, and missing forms', () => {
  assert.equal(maxViolation({ violation_rate: [0.1, 0.7, 0.2] }), 0.7);
  assert.equal(maxViolation({ violation_rate: 0.3 }), 0.3);
  assert.equal(maxViolation({ violation_rate: [] }), null);
  assert.equal(maxViolation(null), null);
});
