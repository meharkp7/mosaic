import numpy as np
from environment.environment import MosaicEnv
from environment.benchmark import SCENARIOS
from environment.causal_controller import IPWBelief

def test_ipw_low_propensity_updates_more_than_high():
    env = MosaicEnv(SCENARIOS["B2_heterogeneous"]); env.reset(seed=11000)
    item = env.catalog[0]; obs = np.zeros(161, dtype=np.float32); obs[6] = 1.0
    moves = {}
    for p in (0.05, 1.0):
        b = IPWBelief(12, 0); before = b.particles[0][1].pref.copy()
        b.advance(0, item, [0], obs, propensity=p); moves[p] = float(np.abs(b.particles[0][1].pref - before).sum())
    assert moves[0.05] >= moves[1.0]
    assert abs(b.weights.sum() - 1) < 1e-6
