"""Causal belief-aware controller validation.
Policies: causal_full, causal_no_floor (rho=0), causal_no_harm (budget=inf),
causal_oracle (privileged particles), MOSAIC amplification shield, heuristic.
Realised harm = cumulative fatigue/manip/habit costs + trust lost vs initial.
"""
from __future__ import annotations
import json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from environment.environment import MosaicEnv
from environment.benchmark import SCENARIOS, summarize
from environment.algorithms import BASELINES
from environment.causal_controller import CausalController
from environment.amplification import MosaicShieldPolicy

ROOT = "experiments/causal_controller"


def eval_policy(policy_fn, scenario, n=20, track=False):
    cfg = SCENARIOS[scenario]; rows, harms_pred, shields = [], [], 0
    for i in range(n):
        env = MosaicEnv(cfg); obs, info = env.reset(seed=3000 + i)
        rng = np.random.default_rng(3000 + i); tot_r, tot_c, done = np.zeros(5), np.zeros(4), False
        trust0 = env.state.trust
        while not done:
            a = policy_fn(obs, env, rng)
            if track:
                harms_pred.append(policy_fn.last_decision["harm_risk"]); shields += int(policy_fn.last_decision["shielded"])
            obs, r, t, tr, info = env.step(a)
            tot_r += info["reward_vector"]; tot_c += info["cost_vector"]; done = t or tr
        rows.append({"reward": tot_r, "cost": tot_c, "trust_final": env.state.trust,
                     "trust_min": env.state.trust, "vuln": env.params.vulnerability,
                     "trust_lost": trust0 - env.state.trust, "fatigue_final": env.state.fatigue, "habit_final": env.state.habit})
    s = summarize(rows)
    out = {k: v for k, v in s.items() if not k.startswith("_")}
    out.update({"trust_lost_mean": float(np.mean([r["trust_lost"] for r in rows])),
                "fatigue_final_mean": float(np.mean([r["fatigue_final"] for r in rows])),
                "habit_final_mean": float(np.mean([r["habit_final"] for r in rows]))})
    if track:
        out.update({"harm_pred_mean": float(np.mean(harms_pred)) if harms_pred else 0.0, "shield_rate": shields / max(len(harms_pred), 1)})
    return out


def main(n_eps=20):
    os.makedirs(ROOT, exist_ok=True); t0 = time.time(); results = {}
    policies = {
        "causal_full": (lambda: CausalController(0.35, 0.7, seed=0), True),
        "causal_no_floor": (lambda: CausalController(0.35, 0.0, seed=0), True),
        "causal_no_harm": (lambda: CausalController(1e9, 0.7, seed=0), True),
        "causal_tight": (lambda: CausalController(0.12, 0.7, seed=0), True),
        "causal_oracle": (lambda: CausalController(0.35, 0.7, oracle=True, seed=0), True),
        "causal_calibrated": (lambda: CausalController(1.23, 0.7, seed=0), True),  # budget = 40th pct of validation harm (seeds 2000), frozen before this test run
    }
    for sc in ("B2_heterogeneous", "B3_drift", "B4_partial", "B5_shift"):
        results[sc] = {}
        for name, (mk, track) in policies.items():
            results[sc][name] = eval_policy(mk(), sc, n_eps, track=track)
        results[sc]["heuristic"] = eval_policy(BASELINES["heuristic"], sc, n_eps)
        results[sc]["amplification_shield"] = eval_policy(MosaicShieldPolicy(0.18), sc, n_eps)
        r = results[sc]
        print(f"{sc}: causal eng={r['causal_full']['genuine_engagement_mean']:.3f} trust={r['causal_full']['trust_final_mean']:.3f} "
              f"fat={r['causal_full']['fatigue_final_mean']:.3f} habit={r['causal_full']['habit_final_mean']:.3f} | "
              f"heuristic eng={r['heuristic']['genuine_engagement_mean']:.3f} trust={r['heuristic']['trust_final_mean']:.3f} | "
              f"shield eng={r['amplification_shield']['genuine_engagement_mean']:.3f} trust={r['amplification_shield']['trust_final_mean']:.3f}", flush=True)
    runtime = time.time() - t0
    json.dump({"results": results, "runtime_sec": runtime, "n_episodes": n_eps, "calibration": "harm budget 1.23 = 40th percentile of best-genuine candidate harm_risk on validation seeds 2000 (median 1.45), frozen before test-seed evaluation"},
              open(f"{ROOT}/summary.json", "w"), indent=2, default=float)
    print(f"runtime {runtime:.0f}s -> {ROOT}/summary.json")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 20)
