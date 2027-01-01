import numpy as np
from environment.environment import MosaicEnv
from environment.benchmark import SCENARIOS
from environment.causal_controller import DebiasedBelief

def test_intrinsic_estimate_is_simplex_and_weights_track():
    b = DebiasedBelief(12, 0)
    env = MosaicEnv(SCENARIOS["B2_heterogeneous"]); env.reset(seed=9000)
    est = b.intrinsic_estimate(); assert abs(est.sum() - 1) < 1e-6 and (est > 0).all()
    assert b._w == 1.0  # no genuine clicks yet

def test_debiased_episode_runs():
    from environment.algorithms import BASELINES
    env = MosaicEnv(SCENARIOS["B2_heterogeneous"]); obs, _ = env.reset(seed=9000)
    b = DebiasedBelief(12, 0); rng = np.random.default_rng(0); prev = None; done = False
    while not done:
        if prev is not None: b.advance(prev[0], prev[1], env._history_topics, obs)
        a = BASELINES["heuristic"](obs, env, rng); item = env.catalog[a] if a < 24 else None
        obs, _, t, tr, _ = env.step(a); prev = (a, item); done = t or tr
    assert abs(b.intrinsic_estimate().sum() - 1) < 1e-6
