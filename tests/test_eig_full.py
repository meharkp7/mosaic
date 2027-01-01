"""Full-posterior EIG (item 9): MI form is non-negative, sees disagreement
the dominant-topic form misses, and the policy takes valid actions."""
import numpy as np

from environment.benchmark import SCENARIOS
from environment.causal_controller import make_belief
from environment.eig_probing import (
    EIGProbingPolicy,
    FullEIGProbingPolicy,
    expected_information_gain,
    expected_information_gain_full,
)
from environment.environment import MosaicEnv


def _belief_and_items():
    env = MosaicEnv(SCENARIOS["B2_heterogeneous"])
    env.reset(seed=3)
    return make_belief("tracking", 12, 0), env.catalog


def test_full_eig_nonnegative_and_finite():
    belief, items = _belief_and_items()
    for it in items[:6]:
        v = expected_information_gain_full(belief, it)
        assert np.isfinite(v) and v >= 0.0


def test_full_eig_sees_what_dominant_topic_misses():
    # Force every particle onto the same dominant topic while keeping
    # full-vector disagreement: dominant-topic EIG collapses, full EIG not.
    belief, items = _belief_and_items()
    k = len(belief.particles[0][1].pref)
    for j, (_, s) in enumerate(belief.particles):
        rest = np.full(k - 1, 0.45 / max(k - 1, 1)) * (0.4 + 0.15 * j)
        s.pref = np.concatenate([[0.55], rest]); s.pref /= s.pref.sum()
    assert len({int(np.argmax(s.pref)) for _, s in belief.particles}) == 1
    full = max(expected_information_gain_full(belief, it) for it in items)
    dom = max(expected_information_gain(belief, it) for it in items)
    assert full > dom


def test_full_eig_policy_valid_actions():
    env = MosaicEnv(SCENARIOS["B2_heterogeneous"])
    obs, info = env.reset(seed=5)
    pol = FullEIGProbingPolicy()
    rng = np.random.default_rng(0)
    for _ in range(8):
        a = pol(obs, env, rng)
        assert env.action_masks()[a]
        obs, _, t, tr, info = env.step(a)
        if t or tr:
            break
    assert pol.last_decision["eig"] >= 0.0
    assert isinstance(EIGProbingPolicy(), EIGProbingPolicy)
