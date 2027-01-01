import numpy as np
from environment.environment import MosaicEnv
from environment.benchmark import SCENARIOS
from environment.probing import ActiveProbingPolicy

def test_active_probing_valid_and_relevant():
    env = MosaicEnv(SCENARIOS["B2_heterogeneous"]); obs, _ = env.reset(seed=7000)
    pol = ActiveProbingPolicy(0.7); rng = np.random.default_rng(0)
    for _ in range(5):
        a = pol(obs, env, rng); assert env.action_masks()[a]
        assert pol.last_decision["mean_g"] >= 0.7 * pol.last_decision["gmax"] - 1e-9
        obs, _, t, tr, _ = env.step(a)
        if t or tr: break
