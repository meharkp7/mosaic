import numpy as np
from environment.environment import MosaicEnv
from environment.benchmark import SCENARIOS
from environment.eig_probing import EIGProbingPolicy, expected_information_gain, topic_posterior
from environment.causal_controller import make_belief

def test_eig_nonnegative_and_posterior_valid():
    b = make_belief("tracking", 12, 0)
    env = MosaicEnv(SCENARIOS["B2_heterogeneous"]); env.reset(seed=9000)
    q = topic_posterior(b); assert abs(q.sum() - 1) < 1e-6
    assert all(expected_information_gain(b, it) >= 0 for it in env.catalog[:5])

def test_eig_policy_valid_relevant_actions():
    env = MosaicEnv(SCENARIOS["B2_heterogeneous"]); obs, _ = env.reset(seed=9000)
    pol = EIGProbingPolicy(0.7); rng = np.random.default_rng(0)
    for _ in range(5):
        a = pol(obs, env, rng); assert env.action_masks()[a]
        assert pol.last_decision["mean_g"] >= 0.7 * pol.last_decision["gmax"] - 1e-9
        obs, _, t, tr, _ = env.step(a)
        if t or tr: break
