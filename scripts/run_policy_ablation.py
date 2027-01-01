"""Policy architecture ablation: flat categorical vs item-scoring policy.
Equal budget (50k), PPO, ent 0.03, validation-selected checkpoints, test id."""
from __future__ import annotations
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from environment.environment import MosaicEnv
from environment.benchmark import SCENARIOS, evaluate
from environment.algorithms import PPOTrainer
from environment.checkpointing import train_with_selection

ROOT = "experiments/policy_ablation"


def one(scenario, arch, seed, steps):
    factory = lambda: PPOTrainer(lambda: MosaicEnv(SCENARIOS[scenario]), mode="ppo", seed=seed, arch=arch)
    tr, rep = train_with_selection(factory, scenario, total_steps=steps, interval=10000,
                                   out_dir=f"{ROOT}/runs/{scenario}_{arch}_s{seed}", n_val=20)
    test_best = evaluate(lambda o, e, r: tr.predict(o, e.action_masks()), scenario, split="id_test", n_episodes=20)
    return {"scenario": scenario, "arch": arch, "seed": seed,
            "best_val_eng": rep["best_validation"]["engagement"], "final_collapsed": rep["final"]["collapsed"],
            "test_eng": test_best["genuine_engagement_mean"], "test_trust": test_best["trust_final_mean"],
            "ev": float(np.mean([d["explained_var_eng"] for d in tr.diagnostics[-10:]]))}


def _task(t):
    return one(*t)


def main(steps=50000):
    os.makedirs(ROOT, exist_ok=True); rows = []
    from concurrent.futures import ProcessPoolExecutor
    tasks = [(sc, arch, s, steps) for sc in ("B2_heterogeneous",) for arch in ("flat", "scorer") for s in (0, 1, 2)]
    with ProcessPoolExecutor(max_workers=4) as ex:
        for r in ex.map(_task, tasks):
            rows.append(r); print(f"{r['scenario']} {r['arch']} s{r['seed']}: test_eng={r['test_eng']:.3f} trust={r['test_trust']:.3f} EV={r['ev']:.3f} finalColl={r['final_collapsed']}", flush=True)
    json.dump(rows, open(f"{ROOT}/summary.json", "w"), indent=2)
    for arch in ("flat", "scorer"):
        v = [r for r in rows if r["arch"] == arch]
        print(f"{arch}: test_eng={np.mean([r['test_eng'] for r in v]):.3f}±{np.std([r['test_eng'] for r in v]):.3f} EV={np.mean([r['ev'] for r in v]):.3f} collapse={np.mean([r['final_collapsed'] for r in v]):.2f}")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 50000)
