"""Runner coverage: environment.experiments / environment.sweep entry
points (previously 0% — only exercised via __main__) and the
cross-session carry-over branch of CrossSessionEnv."""
import json
import os

import numpy as np
import pytest

from environment.algorithms import BASELINES
from environment.benchmark import SCENARIOS
from environment.cross_session import CrossSessionEnv, run_cross_session


def test_experiments_run_tiny(tmp_path):
    from environment.experiments import run

    out = run(mode="ppo", scenario="B1_stationary", steps=256, seed=0,
              out_root=str(tmp_path))
    assert os.path.isdir(out)
    for name in ("checkpoint.pt", "metrics.json", "summary.md"):
        assert os.path.exists(os.path.join(out, name)), name
    metrics = json.load(open(os.path.join(out, "metrics.json")))
    assert metrics["mode"] == "ppo" and metrics["scenario"] == "B1_stationary"
    # every baseline plus the trained mode is compared, internals stripped
    assert "heuristic" in metrics["comparison"] and "ppo" in metrics["results"]
    assert not any(k.startswith("_") for v in metrics["results"].values() for k in v)
    # checkpoint selection ran: a snapshot was chosen and the final
    # checkpoint is reported separately (collapse is never hidden)
    assert metrics["selection"]["selected_step"] in (64, 128, 192, 256)
    assert metrics["final_checkpoint"]["step"] == 256
    assert "collapsed" in metrics["best_validation"]


def test_sweep_run_tiny(tmp_path):
    from environment.sweep import run_sweep

    path = run_sweep(["B1_stationary"], ["ppo"], [0], steps=256, n_eval=2,
                     out_root=str(tmp_path))
    assert os.path.exists(path)
    data = json.load(open(path))
    sc = data["B1_stationary"]
    assert "heuristic" in sc["baselines"]
    assert "ppo@1.0" in sc["modes"]
    agg = sc["modes"]["ppo@1.0"]
    assert agg["per_seed"] and "genuine_engagement_mean" in agg
    # sweep also evaluates the selected (not final) checkpoint per seed
    assert agg["per_seed"][0]["selected_step"] in (64, 128, 192, 256)
    assert "final_collapsed" in agg["per_seed"][0]


def test_sweep_helpers():
    from environment.sweep import _agg, _clean

    assert _clean({"a": 1, "_R": [1]}) == {"a": 1}
    row = {"genuine_engagement_mean": 2.0, "trust_final_mean": 0.5,
           "worst_group_engagement": 1.0, "violation_rate": [0.1, 0.4],
           "cvar_cost": [1.0, 2.0]}
    agg = _agg([row, row])
    assert agg["genuine_engagement_mean"] == 2.0
    assert agg["violation_rate_max"] == pytest.approx(0.4)
    assert agg["cvar_cost_max"] == 2.0


def test_cross_session_carry_over_after_episode_end():
    # gap_hours=0 -> decay == 1, so the carried latent state must survive
    # into the next session unchanged (trust/fatigue/habit carried, not reset)
    env = CrossSessionEnv(SCENARIOS["B2_heterogeneous"], gap_hours=0.0)
    env.reset(seed=11, options={"new_user": True})
    rng = np.random.default_rng(0)
    done, steps = False, 0
    while not done and steps < 500:
        _, _, term, trunc, _ = env.step(BASELINES["heuristic"](env._obs(), env, rng))
        done, steps = term or trunc, steps + 1
    assert done
    carried = env.state.copy()
    env.reset(seed=12)
    assert env.session_index == 2
    assert env.state.trust == pytest.approx(carried.trust)
    assert env.state.fatigue == pytest.approx(carried.fatigue)
    assert env.state.habit == pytest.approx(carried.habit)


def test_cross_session_long_gap_decays_toward_baseline():
    env = CrossSessionEnv(SCENARIOS["B2_heterogeneous"], gap_hours=240.0)
    env.reset(seed=11, options={"new_user": True})
    # force a distinctive carried state, then a very long gap
    env.state.fatigue = 0.9
    env._carry = env.state.copy()
    env.reset(seed=12)
    # fatigue decays toward the 0.05 baseline, trust toward 0.75
    assert env.state.fatigue < 0.2
    assert abs(env.state.trust - 0.75) < abs(0.9 - 0.75)


def test_run_cross_session_structure():
    out = run_cross_session(BASELINES["heuristic"], n_users=2, n_sessions=2,
                            gap_hours=12.0, seed0=7000)
    for key in ("persistent", "fresh"):
        assert key in out
        assert len(out[key]["eng_trend"]) == 2
        assert np.isfinite(out[key]["eng_last"])
    assert out["gap_hours"] == 12.0 and out["n_sessions"] == 2
