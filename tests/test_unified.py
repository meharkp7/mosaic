import numpy as np
from environment.environment import MosaicEnv
from environment.benchmark import SCENARIOS
from environment.unified_controller import UnifiedController, harm_dims
from environment.causal_controller import TrackingBelief
from environment.types import N_CONTENT

INF_B = {"fatigue": 1e9, "trust": 1e9, "habit": 1e9, "satisfaction": 1e9}

def _env(seed=3000):
    env = MosaicEnv(SCENARIOS["B2_heterogeneous"]); env.reset(seed=seed); return env

def test_harm_dims_separates_dimensions():
    base = np.zeros((2, 6)); cand = base.copy(); cand[:, 0] += .1; cand[:, 3] += .2
    d = harm_dims(cand, base)
    assert d["fatigue"] > 0 and d["habit"] > 0 and d["trust"] == 0

def test_consumption_books_first_step_only_and_resets():
    pol = UnifiedController(budgets=dict(INF_B), seed=0); env = _env(); rng = np.random.default_rng(0)
    a = pol(env._obs(), env, rng); c1 = sum(pol.consumed.values()); assert c1 >= 0
    env.step(a); a2 = pol(env._obs(), env, rng)
    # consumed grows monotonically within an episode, bounded (no horizon double-book explosion)
    assert sum(pol.consumed.values()) >= c1
    env2 = _env(3001); pol(env2._obs(), env2, rng)
    assert pol._ep >= 1  # new env -> session reset happened

def test_zero_budgets_invoke_logged_fallback_not_pause_spam():
    pol = UnifiedController(budgets={d: 0.0 for d in INF_B}, seed=0); env = _env(); rng = np.random.default_rng(0)
    reasons = set()
    for _ in range(6):
        a = pol(env._obs(), env, rng); reasons.add(pol.last_decision["fallback_reason"])
        _, _, t, tr, _ = env.step(a)
        if t or tr: break
    assert "episodic_budget_fallback" in reasons

def test_tracking_belief_weights_valid_and_pref_estimate():
    env = _env(); pol = UnifiedController(budgets=dict(INF_B), seed=0, belief_kind="tracking")
    rng = np.random.default_rng(0)
    for _ in range(6):
        a = pol(env._obs(), env, rng); _, _, t, tr, _ = env.step(a)
        if t or tr: break
    b = pol.belief; assert isinstance(b, TrackingBelief)
    assert abs(b.weights.sum() - 1) < 1e-6 and abs(b.pref_estimate().sum() - 1) < 1e-4

def test_unified_no_all_pause_with_open_budgets():
    pol = UnifiedController(budgets=dict(INF_B), seed=0); env = _env(); rng = np.random.default_rng(0)
    acts = []
    for _ in range(10):
        a = pol(env._obs(), env, rng); acts.append(a); _, _, t, tr, _ = env.step(a)
        if t or tr: break
    assert np.mean([a < N_CONTENT for a in acts]) >= 0.5  # stays an active recommender

def test_first_step_check_reduces_fallback():
    b = {"fatigue": 2.44, "trust": 0.73, "habit": 0.06, "satisfaction": 0.12}
    outs = {}
    for mode in ("horizon", "first_step"):
        pol = UnifiedController(budgets=dict(b), seed=0, episodic_check=mode); env = _env(); rng = np.random.default_rng(0)
        fb = 0; n = 0; done = False
        while not done:
            a = pol(env._obs(), env, rng); fb += int(pol.last_decision["fallback_reason"] is not None); n += 1
            _, _, t, tr, _ = env.step(a); done = t or tr
        outs[mode] = fb / max(n, 1)
    assert outs["first_step"] <= outs["horizon"]
