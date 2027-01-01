"""Unified controller staged evaluation.
Stage A calibration (validation seeds 2000 only) -> frozen per-dim budgets.
Stage B belief quality (offline diagnostics; ground truth read ONLY here).
Stage C confirmatory (test seeds 3000, 20 eps/policy/scenario), ablations,
paired bootstrap CIs vs the frozen existing causal controller.
"""
from __future__ import annotations
import json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from environment.environment import MosaicEnv
from environment.benchmark import SCENARIOS, summarize
from environment.algorithms import BASELINES
from environment.causal_controller import CausalController, BeliefState, TrackingBelief
from environment.unified_controller import UnifiedController, DIMS
from environment.amplification import MosaicShieldPolicy
from environment import simulation as sim

ROOT = "experiments/unified"
INF = {d: 1e18 for d in DIMS}


def eval_policy(make, scenario, n=20, seed_base=3000):
    cfg = SCENARIOS[scenario]; pol = make(); rows, eps = [], []
    for i in range(n):
        env = MosaicEnv(cfg); obs, info = env.reset(seed=seed_base + i)
        rng = np.random.default_rng(seed_base + i); tot_r, tot_c, done = np.zeros(5), np.zeros(4), False
        trust0, steps, pauses = env.state.trust, 0, 0
        while not done:
            a = pol(obs, env, rng); pauses += int(a >= 24); steps += 1
            obs, r, t, tr, info = env.step(a)
            tot_r += info["reward_vector"]; tot_c += info["cost_vector"]; done = t or tr
        rows.append({"reward": tot_r, "cost": tot_c, "trust_final": env.state.trust,
                     "trust_min": env.state.trust, "vuln": env.params.vulnerability})
        eps.append({"engagement": float(tot_r[0]), "trust_final": float(env.state.trust),
                    "trust_lost": float(trust0 - env.state.trust), "fatigue_final": float(env.state.fatigue),
                    "habit_final": float(env.state.habit), "fatigue_cost": float(tot_c[0]),
                    "manip_cost": float(tot_c[1]), "habit_cost": float(tot_c[2]), "steps": steps,
                    "pause_frac": pauses / max(steps, 1), "vuln": float(env.params.vulnerability)})
    s = summarize(rows)
    out = {k: v for k, v in s.items() if not k.startswith("_")}
    out.update({"trust_lost": float(np.mean([e["trust_lost"] for e in eps])),
                "fatigue_final": float(np.mean([e["fatigue_final"] for e in eps])),
                "habit_final": float(np.mean([e["habit_final"] for e in eps])),
                "steps_mean": float(np.mean([e["steps"] for e in eps])),
                "pause_frac": float(np.mean([e["pause_frac"] for e in eps]))})
    if isinstance(pol, UnifiedController):
        log = pol.decision_log
        out.update({"fallback_rate": float(np.mean([x["fallback_reason"] is not None for x in log])) if log else 0.0,
                    "budget_exhaustion_eps": None})
    return out, eps


def calibrate():
    pol_eps = []
    for i in range(10):
        pol = UnifiedController(budgets=dict(INF), seed=0)
        env = MosaicEnv(SCENARIOS["B2_heterogeneous"]); obs, info = env.reset(seed=2000 + i)
        rng = np.random.default_rng(2000 + i); done = False
        while not done:
            a = pol(obs, env, rng); obs, _, t, tr, info = env.step(a); done = t or tr
        pol_eps.append(dict(pol.consumed))
    budgets = {d: float(np.median([e[d] for e in pol_eps])) for d in DIMS}
    dist = {d: [float(x) for x in np.quantile([e[d] for e in pol_eps], [0.25, 0.5, 0.75])] for d in DIMS}
    json.dump({"budgets_frozen_from_validation_seeds_2000": budgets, "episode_consumption_quantiles": dist},
              open(f"{ROOT}/calibration.json", "w"), indent=2)
    return budgets


def belief_quality():
    out = {}
    for sc in ("B2_heterogeneous", "B3_drift", "B4_partial"):
        for kind, mk in (("baseline6", lambda: BeliefState(6, 0)), ("tracking12", lambda: TrackingBelief(12, 0))):
            env = MosaicEnv(SCENARIOS[sc]); belief = mk(); obs, info = env.reset(seed=3000)
            rng = np.random.default_rng(3000); pref_err, fat_err, lls, ess = [], [], [], []
            from environment.algorithms import BASELINES as B
            for step in range(60):
                a = B["heuristic"](obs, env, rng)
                item = env.catalog[a] if a < 24 else None
                if item is not None:  # predictive loglik of the coming click under the belief
                    ps = [sim.response_probs(p, s, item, 0.0)[1] for p, s in belief.particles]
                    pc = float(np.clip(np.mean(ps) * 0.7 + 0.15, 0.02, 0.98))
                obs, _, t, tr, info = env.step(a)
                belief.advance(a, item, env._history_topics, obs)
                if item is not None: lls.append(float(np.log(pc if obs[6] > 0.5 else 1 - pc)))
                w = belief.weights
                est_pref = np.average(np.stack([s.pref for _, s in belief.particles]), axis=0, weights=w)
                pref_err.append(float(np.linalg.norm(est_pref - env.state.pref)))  # OFFLINE diagnostic only
                fat_err.append(float(abs(np.average([s.fatigue for _, s in belief.particles], weights=w) - env.state.fatigue)))
                ess.append(float(1 / np.sum(w ** 2)))
                if t or tr: obs, info = env.reset(seed=3000 + step)
            out[f"{sc}|{kind}"] = {"pref_error_mean": float(np.mean(pref_err[-30:])),
                                   "fatigue_error_mean": float(np.mean(fat_err[-30:])),
                                   "pred_loglik_mean": float(np.mean(lls)) if lls else None,
                                   "ess_mean": float(np.mean(ess))}
    return out


def boot_ci(d, n=2000, seed=0):
    rng = np.random.default_rng(seed); d = np.asarray(d)
    if len(d) < 2: return [float(d.mean())] * 2
    m = [rng.choice(d, len(d), replace=True).mean() for _ in range(n)]
    return [float(np.quantile(m, .025)), float(np.quantile(m, .975))]


def main(n_eps=20):
    os.makedirs(ROOT, exist_ok=True); t0 = time.time()
    budgets = calibrate(); print("frozen budgets:", budgets, flush=True)
    bq = belief_quality(); json.dump(bq, open(f"{ROOT}/belief_quality.json", "w"), indent=2)
    print("belief quality:", json.dumps(bq, indent=1), flush=True)
    variants = {
        "existing_causal": lambda: CausalController(1.23, 0.7, seed=0),
        "episodic_only": lambda: UnifiedController(budgets, belief_kind="baseline", seed=0),
        "belief_only": lambda: UnifiedController(None, belief_kind="tracking", episodic=False, seed=0),
        "unified": lambda: UnifiedController(budgets, belief_kind="tracking", seed=0),
        "unified_no_floor": lambda: UnifiedController(budgets, belief_kind="tracking", relevance_floor=0.0, seed=0),
        "unified_misspec": lambda: UnifiedController(budgets, belief_kind="tracking", misspec=0.4, seed=0),
        "oracle_unified": lambda: UnifiedController(budgets, belief_kind="tracking", oracle=True, seed=0),
        "heuristic": lambda: BASELINES["heuristic"],
        "amplification_shield": lambda: MosaicShieldPolicy(0.18),
    }
    results, paired = {}, {}
    for sc in ("B1_stationary", "B2_heterogeneous", "B3_drift", "B4_partial", "B5_shift"):
        results[sc] = {}; per_ep = {}
        for name, mk in variants.items():
            results[sc][name], per_ep[name] = eval_policy(mk, sc, n_eps)
        # paired vs frozen existing causal (same episode seeds = matched users)
        paired[sc] = {}
        base = np.array([e["engagement"] for e in per_ep["existing_causal"]])
        for name in variants:
            d = np.array([e["engagement"] for e in per_ep[name]]) - base
            paired[sc][name] = {"eng_diff_mean": float(d.mean()), "eng_diff_ci95": boot_ci(d)}
        print(f"{sc}: unified eng={results[sc]['unified']['genuine_engagement_mean']:.3f} "
              f"trust={results[sc]['unified']['trust_final_mean']:.3f} fatF={results[sc]['unified']['fatigue_final']:.3f} | "
              f"existing eng={results[sc]['existing_causal']['genuine_engagement_mean']:.3f} fatF={results[sc]['existing_causal']['fatigue_final']:.3f} | "
              f"heuristic eng={results[sc]['heuristic']['genuine_engagement_mean']:.3f}", flush=True)
    runtime = time.time() - t0
    json.dump({"budgets": budgets, "belief_quality": bq, "results": results, "paired_vs_existing_causal": paired,
               "runtime_sec": runtime, "n_episodes": n_eps},
              open(f"{ROOT}/summary.json", "w"), indent=2, default=float)
    print(f"runtime {runtime:.0f}s -> {ROOT}/summary.json")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 20)
