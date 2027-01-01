"""Broader scorer-policy benchmark: PPO + Lagrangian(scorer, frozen 0.6 budgets)
vs heuristic, B1-B5, 3 seeds, 50k, validation-selected checkpoints."""
from __future__ import annotations
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from environment.environment import MosaicEnv
from environment.benchmark import SCENARIOS, evaluate
from environment.algorithms import PPOTrainer, BASELINES
from environment.checkpointing import train_with_selection

ROOT = "experiments/policy_benchmark"


def _task(t):
    scenario, mode, seed, steps = t
    factory = lambda: PPOTrainer(lambda: MosaicEnv(SCENARIOS[scenario]), mode=mode, seed=seed, budget_scale=0.6)
    tr, rep = train_with_selection(factory, scenario, total_steps=steps, interval=10000,
                                   out_dir=f"{ROOT}/runs/{scenario}_{mode}_s{seed}", n_val=20)
    split = "ood_test" if scenario.startswith("B5") else "id_test"
    tb = evaluate(lambda o, e, r: tr.predict(o, e.action_masks()), scenario, split=split, n_episodes=20)
    return {"scenario": scenario, "mode": mode, "seed": seed, "final_collapsed": rep["final"]["collapsed"],
            "test_eng": tb["genuine_engagement_mean"], "test_trust": tb["trust_final_mean"],
            "test_worst": tb["worst_group_engagement"], "test_viol": float(max(tb["violation_rate"]))}


def main(steps=50000):
    os.makedirs(ROOT, exist_ok=True)
    from concurrent.futures import ProcessPoolExecutor
    tasks = [(sc, m, s, steps) for sc in SCENARIOS for m in ("ppo", "lagrangian") for s in (0, 1, 2)]
    rows = []
    with ProcessPoolExecutor(max_workers=4) as ex:
        for r in ex.map(_task, tasks): rows.append(r); print(r, flush=True)
    heur = {}
    for sc in SCENARIOS:
        split = "ood_test" if sc.startswith("B5") else "id_test"
        h = evaluate(lambda o, e, r: BASELINES["heuristic"](o, e, r), sc, split=split, n_episodes=20)
        heur[sc] = {"test_eng": h["genuine_engagement_mean"], "test_trust": h["trust_final_mean"]}
    json.dump({"rows": rows, "heuristic": heur}, open(f"{ROOT}/summary.json", "w"), indent=2)
    for sc in SCENARIOS:
        line = f"{sc}: heuristic eng={heur[sc]['test_eng']:.3f} trust={heur[sc]['test_trust']:.3f}"
        for m in ("ppo", "lagrangian"):
            v = [r for r in rows if r["scenario"] == sc and r["mode"] == m]
            line += f" | {m} eng={np.mean([r['test_eng'] for r in v]):.3f}±{np.std([r['test_eng'] for r in v]):.3f} trust={np.mean([r['test_trust'] for r in v]):.3f} coll={np.mean([r['final_collapsed'] for r in v]):.2f}"
        print(line)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 50000)
