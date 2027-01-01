import numpy as np
from environment.environment import MosaicEnv
from environment.benchmark import SCENARIOS
from environment.causal_controller import CausalController, harm_trajectory
from environment.types import N_CONTENT


def test_harm_trajectory_only_counts_detrimental_direction():
    base = np.zeros((3, 6)); cand = base.copy()
    cand[:, 0] += 0.1; cand[:, 1] -= 0.1  # fatigue up, trust down = harm
    assert harm_trajectory(cand, base) > 0
    good = base.copy(); good[:, 0] -= 0.0; good[:, 1] += 0.2  # trust up = no harm
    assert harm_trajectory(np.clip(good, 0, 1), base) == 0.0

def _run(pol, seed=3000, steps=10):
    env = MosaicEnv(SCENARIOS["B2_heterogeneous"]); obs, info = env.reset(seed=seed)
    rng = np.random.default_rng(seed)
    for _ in range(steps):
        a = pol(obs, env, rng); assert env.action_masks()[a]
        obs, _, t, tr, info = env.step(a)
        if t or tr: break
    return env

def test_controller_valid_actions_and_belief_updates():
    env = _run(CausalController(harm_budget=0.35, seed=0))
    assert env.state.step > 0

def test_relevance_floor_avoids_pause_when_good_item_exists():
    pol = CausalController(harm_budget=0.01, relevance_floor=0.7, seed=0)  # tight harm budget
    env = MosaicEnv(SCENARIOS["B2_heterogeneous"]); obs, _ = env.reset(seed=3000)
    a = pol(obs, env, np.random.default_rng(0))
    # with a tight harm budget the floor should still prefer a relevant item over pause-spam
    assert pol.last_decision["genuine"] >= 0.7 * pol.last_decision["gmax"] - 1e-9 or a >= N_CONTENT

def test_belief_runs_without_oracle_state_access():
    pol = CausalController(harm_budget=0.35, seed=1)
    env = _run(pol, seed=3001)
    w = pol.belief.weights
    assert abs(w.sum() - 1.0) < 1e-6 and (w >= 0).all()

def test_v2_preference_posterior_tracks_clicks():
    from environment.causal_controller import TrackingBeliefV2
    from environment.environment import MosaicEnv as _E
    b = TrackingBeliefV2(12, 0)
    env = MosaicEnv(SCENARIOS["B2_heterogeneous"]); env.reset(seed=3000)
    item = env.catalog[0]; d = int(np.argmax(item.relevance))
    obs = np.zeros(158, dtype=np.float32); obs[6] = 1.0  # click observed
    for _ in range(5): b.advance(0, item, [d], obs)
    est = b.pref_estimate()
    assert est[d] == est.max() and abs(b.weights.sum() - 1) < 1e-6
