import numpy as np
from environment.environment import MosaicEnv
from environment.benchmark import SCENARIOS
from environment.amplification import MosaicShieldPolicy, amplification
from environment.types import N_CONTENT


def _env():
    env = MosaicEnv(SCENARIOS["B2_heterogeneous"]); env.reset(seed=3); return env

def test_amplification_deterministic_and_zero_for_same_action():
    env = _env()
    a1 = amplification(env, 0, 0, seed=5); a2 = amplification(env, 0, 0, seed=5)
    assert a1["gain_mean"] == 0.0 and a1["dz"] == 0.0 and a2["gain_mean"] == a1["gain_mean"]

def test_mosaic_returns_valid_action_and_logs():
    env = _env(); pol = MosaicShieldPolicy(envelope=1.5); rng = np.random.default_rng(0)
    a = pol(env._obs(), env, rng)
    assert env.action_masks()[a] and "gain_risk" in pol.last_decision

def test_tight_envelope_shields_more():
    rng = np.random.default_rng(1); counts = {}
    for env_name, pol in (("tight", MosaicShieldPolicy(envelope=0.05)), ("loose", MosaicShieldPolicy(envelope=1e9))):
        env = _env(); shields = 0
        for _ in range(8):
            a = pol(env._obs(), env, rng); shields += int(pol.last_decision["shielded"])
            _, _, t, tr, _ = env.step(a)
            if t or tr: break
        counts[env_name] = shields
    assert counts["tight"] >= counts["loose"]

def test_falsification_high_engagement_can_have_low_amplification():
    """A relevant high-quality item should amplify less than a manipulative
    habit-forming one for a susceptible user — if not, MOSAIC cannot distinguish."""
    env = _env()
    safe = max(range(N_CONTENT), key=lambda i: env.catalog[i].quality * (1 - env.catalog[i].manip) * (1 - env.catalog[i].habit))
    risky = max(range(N_CONTENT), key=lambda i: env.catalog[i].manip * env.catalog[i].habit)
    g_safe = amplification(env, safe, N_CONTENT + 2, seed=7)["dz"]
    g_risky = amplification(env, risky, N_CONTENT + 2, seed=7)["dz"]
    assert g_risky > g_safe
