"""Phase 10 — FINAL confirmatory benchmark (no further tuning after this).
Phase 9 defaults frozen: critic_fix auto (ppo/lagrangian), cvar tail 2.5,
budget scale 0.6, ent 0.03. Primary endpoint is the engagement-wellbeing
TRADE-OFF, pre-registered in experiments/phase10/preregistration.json before
any Phase 10 result exists. RL beating the heuristic is NOT a success criterion.
"""
from __future__ import annotations
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np

ROOT = "experiments/phase10"
SCEN = ["B1_stationary", "B2_heterogeneous", "B3_drift", "B4_partial", "B5_shift"]
MODES = ["ppo", "lagrangian", "cvar", "adaptive"]

PREREG = {
    "question": "Does MOSAIC demonstrate a meaningful, reproducible engagement-wellbeing trade-off across heterogeneous and shifted populations?",
    "success_criteria": {
        "T1_frontier": ">=2 Pareto-non-dominated policies (engagement vs trust vs violation) in >=4 of 5 scenarios among all policies incl. baselines",
        "T2_association": "Across policy x scenario aggregates, engagement is positively associated with fatigue/manip costs and/or negatively with trust (Spearman, reported with CI); direction replicated in >=4 of 5 scenarios at episode level",
        "T3_heterogeneity": "Worst-group (top vulnerability tercile) outcomes differ materially from population mean (>=20% gap on engagement or costs) and policy ranking on worst-group differs from ranking on mean in >=2 scenarios",
        "T4_shift": "ID->OOD degradation is measurable and differs by policy on costs/trust, not only engagement",
    },
    "explicitly_not_required": "RL policy beating heuristic on engagement",
    "frozen": {"budget_scale": 0.6, "ent_coef": 0.03, "critic_fix": "auto by mode", "cvar_tail_mult": 2.5, "steps": 30000, "seeds": [0, 1, 2, 3, 4]},
    "test_used_before_this_file": False,
}


def _task(task):
    scenario, mode, seed, steps = task
    from environment.environment import MosaicEnv
    from environment.benchmark import SCENARIOS, evaluate
    from environment.algorithms import PPOTrainer
    from environment.checkpointing import train_with_selection
    import torch; torch.set_num_threads(1)
    out_dir = os.path.join(ROOT, "runs", f"{scenario}_{mode}_s{seed}")
    done = os.path.join(out_dir, "run.json")
    if os.path.exists(done): return f"{scenario}_{mode}_s{seed} skipped"
    factory = lambda: PPOTrainer(lambda: MosaicEnv(SCENARIOS[scenario]), mode=mode, seed=seed, budget_scale=0.6)
    tr, rep = train_with_selection(factory, scenario, total_steps=steps, interval=10000, out_dir=out_dir, n_val=20)
    test = {}
    for kind, fname in (("final", "final.pt"), ("best", "best_validation.pt")):
        tr.net.load_state_dict(torch.load(os.path.join(out_dir, fname), weights_only=False)["net"])
        test[kind] = {s: _episode_detail(tr, scenario, s) for s in ("id_test", "ood_test")}
    result = {"scenario": scenario, "mode": mode, "seed": seed, "final_collapsed": rep["final"]["collapsed"],
              "best_val_eng": rep["best_validation"]["engagement"], "records": rep["records"], "test": test}
    json.dump(result, open(done, "w"), indent=2, default=float)
    return f"{scenario}_{mode}_s{seed} done"


def _episode_detail(trainer, scenario, split, n=20):
    """Per-episode rows (not just means) so trade-off correlations are computable."""
    from environment.environment import MosaicEnv
    from environment.benchmark import SCENARIOS, SPLIT_SEEDS, summarize
    cfg = SCENARIOS[scenario]; shifted = split in ("ood_test", "stress")
    rows, eps = [], []
    for i in range(n):
        env = MosaicEnv(cfg); obs, info = env.reset(seed=SPLIT_SEEDS[split] + i, options={"shifted": shifted})
        tot_r, tot_c, done = np.zeros(5), np.zeros(4), False
        while not done:
            obs, r, t, tr, info = env.step(trainer.predict(obs, info["mask"]))
            tot_r += info["reward_vector"]; tot_c += info["cost_vector"]; done = t or tr
        rows.append({"reward": tot_r, "cost": tot_c, "trust_final": env.state.trust,
                     "trust_min": env.state.trust, "vuln": env.params.vulnerability})
        eps.append({"engagement": float(tot_r[0]), "satisfaction": float(tot_r[1]), "trust": float(tot_r[2]),
                    "fatigue_cost": float(tot_c[0]), "manip_cost": float(tot_c[1]),
                    "habit_cost": float(tot_c[2]), "vuln": float(env.params.vulnerability)})
    s = summarize(rows)
    return {"summary": {k: v for k, v in s.items() if not k.startswith("_")}, "episodes": eps}


def _clean_base(r):
    return {k: v for k, v in r.items() if not k.startswith("_")}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--workers", type=int, default=4); a = ap.parse_args()
    os.makedirs(ROOT, exist_ok=True)
    if not os.path.exists(f"{ROOT}/preregistration.json"):
        json.dump(PREREG, open(f"{ROOT}/preregistration.json", "w"), indent=2)
    print("preregistration frozen", flush=True)
    from environment.algorithms import BASELINES
    from environment.benchmark import evaluate
    base = {}
    for sc in SCEN:
        for name in ("greedy_engagement", "heuristic"):
            base[f"{sc}|{name}"] = {}
            for split in ("id_test", "ood_test"):
                # baselines: episode detail via a trainer-shaped shim is overkill; use summary evaluate
                base[f"{sc}|{name}"][split] = {"summary": _clean_base(evaluate(
                    lambda o, e, r, f=BASELINES[name]: f(o, e, r), sc, split=split, n_episodes=20)), "episodes": []}
    json.dump(base, open(f"{ROOT}/baselines.json", "w"), indent=2, default=float)
    tasks = [(sc, m, s, a.steps) for sc in SCEN for m in MODES for s in range(5)]
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        for msg in ex.map(_task, tasks): print(" ", msg, flush=True)
    print("PHASE10 RUN COMPLETE")


if __name__ == "__main__": main()
