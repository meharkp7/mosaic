"""Trust-floor selection experiment (frozen before test):
- Identical training to lr_confirm (PPO scorer lr=2e-3, 50k, seeds 0-4).
- Only checkpoint selection differs: trust_floor = heuristic policy's
  VALIDATION trust for the scenario (frozen comparator, computed on the val
  namespace; never from RL or test results), eng_frac=0.5 anti-inactivity guard.
- Scenarios B1/B2/B5. Comparison target: lr_confirm.json standard selection.
Artefact: experiments/policy_benchmark/trust_floor.json"""
from __future__ import annotations
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from concurrent.futures import ProcessPoolExecutor
from environment.environment import MosaicEnv
from environment.benchmark import SCENARIOS, evaluate
from environment.algorithms import PPOTrainer, BASELINES
from environment.checkpointing import train_with_selection

ROOT = "experiments/policy_benchmark"


def heuristic_val_trust(scenario):
    h = evaluate(lambda o, e, r: BASELINES["heuristic"](o, e, r), scenario, split="val", n_episodes=20)
    return float(h["trust_final_mean"])


def task(t):
    sc, seed = t
    floor = heuristic_val_trust(sc)
    factory = lambda: PPOTrainer(lambda: MosaicEnv(SCENARIOS[sc]), mode="ppo", seed=seed, lr=0.002)
    out = f"{ROOT}/tf_runs/{sc}_s{seed}"
    tr, rep = train_with_selection(factory, sc, total_steps=50000, interval=10000, out_dir=out, n_val=20, trust_floor=floor)
    split = "ood_test" if sc.startswith("B5") else "id_test"
    fn = lambda o, e, r: tr.predict(o, e.action_masks())
    tb = evaluate(fn, sc, split=split, n_episodes=20)
    return {"scenario": sc, "seed": seed, "split": split, "trust_floor": floor,
            "floor_met": rep["selection"].get("trust_floor_met"), "selected_step": rep["selection"]["selected_step"],
            "best_eng": tb["genuine_engagement_mean"], "best_trust": tb["trust_final_mean"],
            "best_worst": tb["worst_group_engagement"], "final_collapsed": rep["final"]["collapsed"]}


def main():
    tasks = [(sc, s) for sc in ("B1_stationary", "B2_heterogeneous", "B5_shift") for s in range(5)]
    rows = []
    with ProcessPoolExecutor(max_workers=4) as ex:
        for r in ex.map(task, tasks):
            rows.append(r); print(r, flush=True)
    json.dump({"rows": rows, "floors": {sc: heuristic_val_trust(sc) for sc in ("B1_stationary", "B2_heterogeneous", "B5_shift")}},
              open(f"{ROOT}/trust_floor.json", "w"), indent=2)
    print("saved", f"{ROOT}/trust_floor.json")


if __name__ == "__main__":
    main()
