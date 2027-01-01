import numpy as np, pytest
from environment.environment import MosaicEnv
from environment.benchmark import SCENARIOS, holm_correction, probe_subgroup_sacrifice, probe_termination_exploitation, compare_policies_corrected, summarize
from environment.algorithms import BASELINES
from environment.pacing import PacingPolicy
from environment.types import N_CONTENT
from environment.cross_session import CrossSessionEnv

def test_holm_monotone_and_bounded():
    # Holm by hand: sorted p .01,.03,.04 -> adj .03,.06,.06 (monotone envelope)
    adj = holm_correction([0.01, 0.04, 0.03])
    assert adj == pytest.approx([0.03, 0.06, 0.06])
    assert all(0 <= a <= 1 for a in adj)
    assert holm_correction([0.001])[0] == 0.001

def test_pacing_inserts_pause_on_schedule():
    pol = PacingPolicy(pause_every=2)
    env = MosaicEnv(SCENARIOS["B2_heterogeneous"]); obs, info = env.reset(seed=0)
    a1 = pol(obs, env, np.random.default_rng(0))
    obs, *_ = env.step(a1)
    a2 = pol(obs, env, np.random.default_rng(0))
    assert a2 == N_CONTENT + 2

def test_probes_return_evidence():
    fac = lambda: MosaicEnv(SCENARIOS["B2_heterogeneous"])
    s = probe_subgroup_sacrifice(fac, BASELINES["heuristic"], n_episodes=4)
    t = probe_termination_exploitation(fac, BASELINES["heuristic"], n_episodes=4)
    assert "worst_group_engagement_ratio" in s and "passed" in t

def test_corrected_compare_needs_baseline():
    rows = [{"reward": np.array([1.,0,0,0,0]), "cost": np.zeros(4), "trust_final": .5, "trust_min": .5, "vuln": .1} for _ in range(5)]
    res = {"heuristic": summarize(rows), "random": summarize(rows)}
    out = compare_policies_corrected(res, "heuristic")
    assert "random" in out["comparisons"]

def test_train_with_selection_smoke():
    from environment.checkpointing import train_with_selection
    from environment.algorithms import PPOTrainer
    factory = lambda: PPOTrainer(lambda: MosaicEnv(SCENARIOS["B2_heterogeneous"]), mode="ppo", seed=0)
    tr, rep = train_with_selection(factory, "B2_heterogeneous", total_steps=1024, interval=512, n_val=2, rollout=256)
    assert rep["selection"]["selected_step"] in (512, 1024)
    assert rep["final"]["step"] == 1024 and "collapsed" in rep["best_validation"]


def test_new_baselines_valid_actions():
    env = MosaicEnv(SCENARIOS["B2_heterogeneous"]); obs, info = env.reset(seed=0)
    for name in ("wellbeing_greedy", "diverse_greedy"):
        a = BASELINES[name](obs, env, np.random.default_rng(0))
        assert 0 <= a < 24 and env.action_masks()[a]


def test_session_cap_evicts_oldest():
    import server.main as m
    old = m.MAX_SESSIONS; m.MAX_SESSIONS = 2
    try:
        m._sessions.clear()
        m._get_session("cap-a"); m._get_session("cap-b"); m._get_session("cap-c")
        assert len(m._sessions) == 2 and "cap-c" in m._sessions
    finally:
        m.MAX_SESSIONS = old; m._sessions.clear()


def test_cross_session_carry_and_new_user():
    env = CrossSessionEnv(SCENARIOS["B2_heterogeneous"], gap_hours=12)
    env.reset(seed=1, options={"new_user": True})
    u1 = env.params
    for _ in range(5): env.step(0 if env.action_masks()[0] else N_CONTENT)
    env.reset(seed=2)
    assert env.params is u1 and env.session_index == 2
    env.reset(seed=3, options={"new_user": True})
    assert env.session_index == 1
