import dataclasses, numpy as np
from environment.environment import MosaicEnv
from environment.benchmark import SCENARIOS
from environment.algorithms import BASELINES

LONG = dataclasses.replace(SCENARIOS["B2_heterogeneous"], name="LONG", horizon=200, term_scale=0.05, drift_rate=0.0, abrupt_at=-1)

def test_default_term_scale_unchanged():
    assert SCENARIOS["B2_heterogeneous"].term_scale == 1.0

def test_long_session_reaches_far_beyond_natural_length():
    lens = []
    for seed in range(5):
        env = MosaicEnv(LONG); obs, info = env.reset(seed=13000 + seed); rng = np.random.default_rng(seed); done=False; n=0
        while not done and n < 200:
            obs, _, t, tr, info = env.step(BASELINES["heuristic"](obs, env, rng)); done=t or tr; n+=1
        lens.append(n)
    assert float(np.median(lens)) > 50  # natural episodes end ~15 steps at term_scale=1
