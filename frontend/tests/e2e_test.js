import { test } from 'node:test';
import assert from 'node:assert/strict';

// Server is running on port 8000
const BASE_URL = 'http://localhost:8000';

test.describe('MOSAIC API E2E Tests', () => {
  test('health endpoint returns ok', async () => {
    const res = await fetch(`${BASE_URL}/health`);
    const text = await res.text();
    assert.equal(res.status, 200);
    assert.ok(text.includes('ok'));
  });

  test('root endpoint returns metadata', async () => {
    const res = await fetch(`${BASE_URL}/`);
    const body = await res.json();
    assert.equal(res.status, 200);
    assert.equal(body.name, 'MOSAIC');
    assert.equal(body.version, '1.0.0');
    assert.ok(Array.isArray(body.scenarios));
  });

  test('reset creates a session and returns observation', async () => {
    const res = await fetch(`${BASE_URL}/reset`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ task: 'medium', source: 'synthetic' })
    });
    const body = await res.json();
    assert.equal(res.status, 200);
    assert.ok(typeof body.session_id === 'string' && body.session_id.length > 0);
    assert.ok(typeof body.observation === 'object');
    assert.equal(body.source, 'synthetic');
  });

  test('reset with kuairand source', async () => {
    const res = await fetch(`${BASE_URL}/reset`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ task: 'medium', source: 'kuairand' })
    });
    const body = await res.json();
    assert.equal(res.status, 200);
    assert.equal(body.source, 'kuairand');
  });

  test('step heuristic after reset', async () => {
    // First reset
    await fetch(`${BASE_URL}/reset`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ task: 'medium', source: 'synthetic' })
    });
    // Then step with heuristic
    const res = await fetch(`${BASE_URL}/step/heuristic`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' }
    });
    const body = await res.json();
    assert.equal(res.status, 200);
    assert.ok(typeof body.done === 'boolean');
    assert.ok(typeof body.reward === 'number');
    assert.ok(typeof body.info === 'object');
    // source may vary; just check it exists
    assert.ok(body.info.hasOwnProperty('source'));
  });

  test('step/ppo after reset serves on demand (no 404)', async () => {
    // First reset
    await fetch(`${BASE_URL}/reset`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ task: 'medium', source: 'synthetic' })
    });
    // Step with PPO - may train on demand
    const res = await fetch(`${BASE_URL}/step/ppo`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' }
    });
    const body = await res.json();
    // Should not 404; if no checkpoint exists it trains on demand
    assert.ok(res.status !== 404, 'PPO step should not return 404');
    // Observation may be present even on first step
    assert.ok(body.observation !== undefined, 'Observation should be present in response body');
  });

  test('policies endpoint reports availability', async () => {
    const res = await fetch(`${BASE_URL}/policies`);
    const body = await res.json();
    assert.equal(res.status, 200);
    assert.ok(body.ppo === true, 'PPO should be available');
    assert.ok(Array.isArray(body.sources) && body.sources.includes('synthetic'), 'synthetic source should be available');
    assert.ok(Array.isArray(body.sources) && body.sources.includes('kuairand'), 'kuairand source should be available');
  });

  test('state endpoint returns user state', async () => {
    await fetch(`${BASE_URL}/reset`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ task: 'medium', source: 'synthetic' })
    });
    const res = await fetch(`${BASE_URL}/state`);
    const body = await res.json();
    assert.equal(res.status, 200);
    assert.ok(typeof body.step_count === 'number');
    assert.ok(typeof body.user.trust === 'number');
    assert.ok(typeof body.user.fatigue === 'number');
    assert.ok(typeof body.user.habit === 'number');
  });

  test('observation endpoint returns visible state', async () => {
    await fetch(`${BASE_URL}/reset`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ task: 'medium', source: 'synthetic' })
    });
    const res = await fetch(`${BASE_URL}/observation`);
    const body = await res.json();
    assert.equal(res.status, 200);
    const obs = body.observation;
    // Check for expected observation keys (nested under .observation)
    assert.ok(obs.visible_fatigue !== undefined, 'visible_fatigue should be present');
    assert.ok(obs.visible_trust !== undefined, 'visible_trust should be present');
    assert.ok(obs.visible_satisfaction !== undefined, 'visible_satisfaction should be present');
    assert.ok(obs.visible_boredom !== undefined, 'visible_boredom should be present');
    assert.ok(typeof obs.step_count === 'number', 'step_count should be number');
    assert.ok(obs.interest_distribution !== undefined, 'interest_distribution should be present');
    assert.ok(obs.available_content !== undefined, 'available_content should be present');
  });

  test('research summary endpoints do not crash', async () => {
    const endpoints = [
      '/mosaic/amplification-summary',
      '/mosaic/causal-summary',
      '/mosaic/research-summary',
    ];
    for (const ep of endpoints) {
      const res = await fetch(`${BASE_URL}${ep}`);
      const body = await res.json();
      // 200 or 404 is acceptable; 404 means artefact not generated yet
      assert.ok(res.status === 200 || res.status === 404, `${ep} returned ${res.status}, expected 200 or 404`);
    }
  });

  test('kuairand summary endpoint', async () => {
    const res = await fetch(`${BASE_URL}/mosaic/kuairand-summary`);
    const body = await res.json();
    // May be 404 if KuaiRand data not available, that's ok
    assert.ok(res.status === 200 || res.status === 404, `kuairand summary returned ${res.status}, expected 200 or 404`);
  });

  test('delete session endpoint', async () => {
    // Create a session
    await fetch(`${BASE_URL}/reset`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ task: 'medium', source: 'synthetic' })
    });
    // Delete it
    const res = await fetch(`${BASE_URL}/session`, {
      method: 'DELETE'
    });
    const body = await res.json();
    assert.equal(res.status, 200);
    assert.ok(typeof body.deleted === 'boolean');
  });
});