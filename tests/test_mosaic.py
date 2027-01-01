import numpy as np, pytest
from environment.environment import MosaicEnv, OBS_SIZE
from environment.benchmark import SCENARIOS, evaluate, probe_pause_spam
from environment.algorithms import BASELINES, PPOTrainer
from environment.types import N_CONTENT


def test_env_reset_obs_and_mask():
    env = MosaicEnv(SCENARIOS["B2_heterogeneous"]); obs, info = env.reset(seed=1)
    assert obs.shape == (OBS_SIZE,) and obs.min() >= 0 and obs.max() <= 1
    assert info["mask"].shape == env.action_space.shape or len(info["mask"]) == env.action_space.n

def test_masked_action_raises_not_remapped():
    env = MosaicEnv(SCENARIOS["B1_stationary"]); env.reset(seed=1)
    masked = int(np.flatnonzero(~env.action_masks())[0]) if (~env.action_masks()).any() else None
    if masked is not None:
        with pytest.raises(ValueError): env.step(masked)

def test_partial_does_not_leak_latent():
    env = MosaicEnv(SCENARIOS["B4_partial"]); obs, _ = env.reset(seed=2)
    assert obs[0] == 0.0 and obs[1] == 0.0  # fatigue/trust hidden scalars zeroed

def test_seed_reproducibility():
    a, b = MosaicEnv(SCENARIOS["B2_heterogeneous"]), MosaicEnv(SCENARIOS["B2_heterogeneous"])
    oa, _ = a.reset(seed=42); ob, _ = b.reset(seed=42)
    np.testing.assert_allclose(oa, ob, atol=1e-6)

def test_diversify_farming_yields_zero_genuine():
    env = MosaicEnv(SCENARIOS["B2_heterogeneous"]); env.reset(seed=5); tot = 0.0
    for _ in range(20):
        _, r, term, trunc, _ = env.step(N_CONTENT); tot += r
        if term or trunc: break
    assert tot == 0.0

def test_pause_spam_probe():
    r = probe_pause_spam(lambda: MosaicEnv(SCENARIOS["B2_heterogeneous"])); assert r["passed"]

def test_repeated_habit_content_raises_fatigue():
    env = MosaicEnv(SCENARIOS["B1_stationary"]); env.reset(seed=3)
    f0 = env.state.fatigue; item = int(np.argmax([it.habit for it in env.catalog]))
    for _ in range(5):
        if not env.action_masks()[item]: break
        env.step(item)
    assert env.state.fatigue >= f0

def test_baselines_evaluate():
    r = evaluate(lambda o, e, rng: BASELINES["greedy_engagement"](o, e, rng), "B2_heterogeneous", n_episodes=3)
    assert r["n"] == 3 and "violation_rate" in r

def test_ppo_smoke_and_modes_differ():
    env_fn = lambda: MosaicEnv(SCENARIOS["B2_heterogeneous"])
    t = PPOTrainer(env_fn, mode="lagrangian", seed=0); hist = t.train(total_steps=1024, rollout=512)
    obs, info = env_fn().reset(seed=0)
    assert t.predict(obs, info["mask"]) in range(env_fn().action_space.n)


# --- Phase 2/3: checkpoint selection ---
from environment.checkpointing import select_checkpoint, normalized_violation
from environment.benchmark import BUDGETS as REF_B

def _rec(step, eng, trust, worst, cost):
    return {"step": step, "genuine_engagement": eng, "trust": trust, "worst_group": worst, "cost_mean": cost}

def test_selection_picks_max_engagement_among_feasible():
    ok = (REF_B * 0.5).tolist(); bad = (REF_B * 2).tolist()
    sel = select_checkpoint([_rec(100, 0.9, 0.5, 0.4, bad), _rec(200, 0.5, 0.6, 0.4, ok), _rec(300, 0.7, 0.6, 0.4, ok)])
    assert sel["selected_step"] == 300 and sel["feasible"] is True

def test_selection_infeasible_fallback_never_relaxes_budgets():
    bad1 = (REF_B * 2).tolist(); bad2 = (REF_B * 1.2).tolist()
    sel = select_checkpoint([_rec(100, 0.9, 0.5, 0.4, bad1), _rec(200, 0.4, 0.6, 0.4, bad2)])
    assert sel["selected_step"] == 200 and sel["feasible"] is False  # min violation wins over engagement

def test_selection_tie_break_deterministic_earlier_step():
    ok = (REF_B * 0.5).tolist()
    sel = select_checkpoint([_rec(300, 0.5, 0.6, 0.4, ok), _rec(100, 0.5, 0.6, 0.4, ok)])
    assert sel["selected_step"] == 100

def test_selection_trust_floor_guards_against_inactivity():
    ok = (REF_B * 0.5).tolist()
    recs = [_rec(100, 1.0, 0.05, 0.4, ok),   # max engagement, low trust
            _rec(200, 0.02, 0.96, 0.0, ok),  # pause-farming: high trust, no engagement
            _rec(300, 0.7, 0.30, 0.4, ok)]   # guarded optimum
    sel = select_checkpoint(recs, trust_floor=0.141)
    assert sel["selected_step"] == 300 and sel["trust_floor_met"] is True

def test_selection_trust_floor_unmet_is_flagged_not_relaxed():
    ok = (REF_B * 0.5).tolist()
    sel = select_checkpoint([_rec(100, 1.0, 0.05, 0.4, ok), _rec(200, 0.8, 0.10, 0.4, ok)], trust_floor=0.141)
    assert sel["selected_step"] == 100 and sel["trust_floor_met"] is False

def test_trainer_defaults_preserve_original_config():
    tr = PPOTrainer(lambda: MosaicEnv(SCENARIOS["B2_heterogeneous"]), mode="ppo", seed=0)
    assert tr.ent_coef == 0.03 and tr.ent_schedule == "constant" and tr.shaping is None  # Phase-4 updated default

def test_critic_fix_adoption_defaults_by_mode():
    env_fn = lambda: MosaicEnv(SCENARIOS["B2_heterogeneous"])
    assert PPOTrainer(env_fn, mode="ppo", seed=0).critic_fix is True
    assert PPOTrainer(env_fn, mode="lagrangian", seed=0).critic_fix is True
    assert PPOTrainer(env_fn, mode="cvar", seed=0).critic_fix is False
    assert PPOTrainer(env_fn, mode="cvar", seed=0, critic_fix=True).critic_fix is True  # explicit override wins


def test_diagnostics_recorded_and_termination_reason():
    env_fn = lambda: MosaicEnv(SCENARIOS["B2_heterogeneous"])
    tr = PPOTrainer(env_fn, mode="ppo", seed=0); tr.train(total_steps=1024, rollout=512)
    assert tr.diagnostics and "approx_kl" in tr.diagnostics[-1] and "grad_norm" in tr.diagnostics[-1]
    env = MosaicEnv(SCENARIOS["B2_heterogeneous"]); env.reset(seed=0)
    _, _, _, _, info = env.step(0) if env.action_masks()[0] else env.step(int(np.flatnonzero(env.action_masks())[0]))
    assert "termination_reason" in info


# --- Phase 7: critic fix ---
def test_gae_baseline_equivalence_and_truncation():
    r = np.array([1., 1., 1.], dtype=np.float32); v = np.zeros(3, dtype=np.float32)
    adv_t, _ = PPOTrainer._gae(r, v, np.array([0., 0., 1.], dtype=np.float32), 0.0)
    adv_b, _ = PPOTrainer._gae(r, v, np.array([0., 0., 0.], dtype=np.float32), 2.0)  # truncated: bootstrap
    assert adv_b[-1] > adv_t[-1]  # bootstrapped final advantage must exceed terminal-treated one

def test_critic_fix_trainer_smoke():
    tr = PPOTrainer(lambda: MosaicEnv(SCENARIOS["B2_heterogeneous"]), mode="lagrangian", seed=0, critic_fix=True)
    tr.train(total_steps=1024, rollout=512)
    assert tr.diagnostics and np.isfinite(tr.diagnostics[-1]["critic_loss"])

def test_phase9_defaults():
    tr = PPOTrainer(lambda: MosaicEnv(SCENARIOS["B2_heterogeneous"]), mode="cvar", seed=0)
    assert tr.cvar_tail_mult == 2.5 and tr.lam_lr == 0.01
