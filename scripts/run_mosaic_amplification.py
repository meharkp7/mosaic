"""MOSAIC experimental validation. Comparators: heuristic, greedy_engagement,
Phase-10 PPO best checkpoint (seed 0, where present). Primary MOSAIC metric is
measured amplification of CHOSEN actions + shield rate, alongside MOSAIC metrics.
Artefacts: experiments/mosaic_amplification/summary.json + per-policy rows. Runtime tracked.
"""
from __future__ import annotations
import json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from environment.environment import MosaicEnv
from environment.benchmark import SCENARIOS, summarize
from environment.algorithms import BASELINES
from environment.amplification import MosaicShieldPolicy

ROOT = "experiments/mosaic_amplification"


def eval_policy(policy_fn, scenario, n=20, record_shield=False):
    cfg = SCENARIOS[scenario]; rows, amps, shields, decisions = [], [], 0, 0
    for i in range(n):
        env = MosaicEnv(cfg); obs, info = env.reset(seed=3000 + i)
        rng = np.random.default_rng(3000 + i); tot_r, tot_c, done = np.zeros(5), np.zeros(4), False
        while not done:
            a = policy_fn(obs, env, rng)
            if record_shield:
                amps.append(policy_fn.last_decision["gain_risk"]); shields += int(policy_fn.last_decision["shielded"]); decisions += 1
            obs, r, t, tr, info = env.step(a)
            tot_r += info["reward_vector"]; tot_c += info["cost_vector"]; done = t or tr
        rows.append({"reward": tot_r, "cost": tot_c, "trust_final": env.state.trust,
                     "trust_min": env.state.trust, "vuln": env.params.vulnerability})
    s = summarize(rows)
    out = {k: v for k, v in s.items() if not k.startswith("_")}
    if record_shield:
        out.update({"amp_mean": float(np.mean(amps)) if amps else 0.0, "amp_p90": float(np.quantile(amps, .9)) if amps else 0.0,
                    "shield_rate": shields / max(decisions, 1)})
    return out


def ppo_policy(scenario):
    import torch
    from environment.algorithms import PPOTrainer
    path = f"experiments/phase10/runs/{scenario}_ppo_s0/best_validation.pt"
    if not os.path.exists(path): return None
    tr = PPOTrainer(lambda: MosaicEnv(SCENARIOS[scenario]), mode="ppo", seed=0, budget_scale=0.6)
    tr.net.load_state_dict(torch.load(path, weights_only=False)["net"])
    return lambda o, e, r: tr.predict(o, e.action_masks())


def main(n_eps=20):
    os.makedirs(ROOT, exist_ok=True); t0 = time.time(); results = {}
    scenarios = ["B2_heterogeneous", "B3_drift", "B4_partial", "B5_shift"]
    variants = {"mosaic_0.10": MosaicShieldPolicy(0.10), "mosaic_0.18": MosaicShieldPolicy(0.18), "mosaic_0.30": MosaicShieldPolicy(0.30),
                "mosaic_noshield": MosaicShieldPolicy(1e9), "mosaic_misspec": MosaicShieldPolicy(0.18, model_error=0.4)}
    for sc in scenarios:
        results[sc] = {}
        for name, fn in (("heuristic", BASELINES["heuristic"]), ("greedy_engagement", BASELINES["greedy_engagement"])):
            results[sc][name] = eval_policy(fn, sc, n_eps)
        pp = ppo_policy(sc)
        if pp: results[sc]["ppo_phase10"] = eval_policy(pp, sc, n_eps)
        for name, pol in variants.items():
            results[sc][name] = eval_policy(pol, sc, n_eps, record_shield=True)
            r = results[sc][name]
            print(f"{sc} {name}: eng={r['genuine_engagement_mean']:.3f} trust={r['trust_final_mean']:.3f} "
                  f"viol_max={max(r['violation_rate']):.2f} amp={r['amp_mean']:.2f} shield={r['shield_rate']:.2f}", flush=True)
    runtime = time.time() - t0
    json.dump({"results": results, "runtime_sec": runtime, "n_episodes_per_policy": n_eps},
              open(f"{ROOT}/summary.json", "w"), indent=2, default=float)
    print(f"\nruntime {runtime:.0f}s -> {ROOT}/summary.json")
    for sc in scenarios:
        print(f"\n{sc}: heuristic eng={results[sc]['heuristic']['genuine_engagement_mean']:.3f} "
              f"trust={results[sc]['heuristic']['trust_final_mean']:.3f} | mosaic_0.18 eng={results[sc]['mosaic_0.18']['genuine_engagement_mean']:.3f} "
              f"trust={results[sc]['mosaic_0.18']['trust_final_mean']:.3f}")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 20)
