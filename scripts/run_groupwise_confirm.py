"""Adoption confirmation: adv_groupwise=True at lr=2e-3 (current default
operating point), PPO scorer, B1-B5, seeds 0-4, frozen selection protocol.
Paired comparison target: lr_confirm.json (same protocol, groupwise OFF).
Artefact: experiments/policy_benchmark/groupwise_confirm.json"""
from __future__ import annotations
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from concurrent.futures import ProcessPoolExecutor
from environment.environment import MosaicEnv
from environment.benchmark import SCENARIOS, evaluate
from environment.algorithms import PPOTrainer
from environment.checkpointing import train_with_selection

ROOT = "experiments/policy_benchmark"


def task(t):
    sc, seed = t
    factory = lambda: PPOTrainer(lambda: MosaicEnv(SCENARIOS[sc]), mode="ppo", seed=seed, lr=0.002, adv_groupwise=True)
    out = f"{ROOT}/gw2_runs/{sc}_s{seed}"
    tr, rep = train_with_selection(factory, sc, total_steps=50000, interval=10000, out_dir=out, n_val=20)
    split = "ood_test" if sc.startswith("B5") else "id_test"
    fn = lambda o, e, r: tr.predict(o, e.action_masks())
    tb = evaluate(fn, sc, split=split, n_episodes=20)
    tr.net.load_state_dict(torch.load(os.path.join(out, "final.pt"))["net"])
    tf = evaluate(fn, sc, split=split, n_episodes=20)
    return {"scenario": sc, "mode": "ppo", "arch": "scorer", "seed": seed, "split": split,
            "best_eng": tb["genuine_engagement_mean"], "best_trust": tb["trust_final_mean"],
            "best_worst": tb["worst_group_engagement"], "final_eng": tf["genuine_engagement_mean"],
            "final_trust": tf["trust_final_mean"], "final_collapsed": rep["final"]["collapsed"],
            "selected_step": rep["selection"]["selected_step"], "feasible": rep["selection"]["feasible"]}


def main():
    tasks = [(sc, s) for sc in SCENARIOS for s in range(5)]
    rows = []
    with ProcessPoolExecutor(max_workers=4) as ex:
        for r in ex.map(task, tasks):
            rows.append(r); print(r, flush=True)
    json.dump({"rows": rows}, open(f"{ROOT}/groupwise_confirm.json", "w"), indent=2)
    print("saved", f"{ROOT}/groupwise_confirm.json")


if __name__ == "__main__":
    main()
