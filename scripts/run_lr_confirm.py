"""Follow-up confirmation (frozen protocol, same as confirm5):
- PPO scorer lr=2e-3, B1-B5, seeds 0-4 (candidate adoption vs lr=1e-3 confirm5)
- Recurrent PPO lr=1e-3 on B3/B4, seeds 0-4 (queued confirmation)
- Lagrangian scorer lr=1e-3 budget_scale=0.4 on B2, seeds 0-4 (trust-targeted)
Validation-only checkpoint selection; final checkpoints always reported.
Artefact: experiments/policy_benchmark/lr_confirm.json (new file; confirm5 untouched).
"""
from __future__ import annotations
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from environment.environment import MosaicEnv
from environment.benchmark import SCENARIOS, evaluate
from environment.algorithms import PPOTrainer
from environment.checkpointing import train_with_selection

ROOT = "experiments/policy_benchmark"


def _task(t):
    kind, scenario, seed = t
    if kind == "lr2_ppo":
        factory = lambda: PPOTrainer(lambda: MosaicEnv(SCENARIOS[scenario]), mode="ppo", seed=seed, lr=0.002)
        mode, arch = "ppo", "scorer"
    elif kind == "recurrent":
        factory = lambda: PPOTrainer(lambda: MosaicEnv(SCENARIOS[scenario]), mode="ppo", seed=seed, arch="recurrent")
        mode, arch = "ppo", "recurrent"
    elif kind == "trust_lagrangian":
        factory = lambda: PPOTrainer(lambda: MosaicEnv(SCENARIOS[scenario]), mode="lagrangian", seed=seed, budget_scale=0.4)
        mode, arch = "lagrangian", "scorer"
    else:
        raise ValueError(kind)
    out = f"{ROOT}/lr_runs/{kind}_{scenario}_s{seed}"
    tr, rep = train_with_selection(factory, scenario, total_steps=50000, interval=10000, out_dir=out, n_val=20)
    split = "ood_test" if scenario.startswith("B5") else "id_test"
    if arch == "recurrent":
        fn = lambda o, e, r: tr.predict_recurrent(o, e)
    else:
        fn = lambda o, e, r: tr.predict(o, e.action_masks())
    tb = evaluate(fn, scenario, split=split, n_episodes=20)
    # final checkpoint: reload final weights and evaluate deterministically
    import torch
    tr.net.load_state_dict(torch.load(os.path.join(out, "final.pt"))["net"])
    tf = evaluate(fn, scenario, split=split, n_episodes=20)
    return {"kind": kind, "scenario": scenario, "mode": mode, "arch": arch, "seed": seed, "split": split,
            "best_eng": tb["genuine_engagement_mean"], "best_trust": tb["trust_final_mean"],
            "best_worst": tb["worst_group_engagement"],
            "final_eng": tf["genuine_engagement_mean"], "final_trust": tf["trust_final_mean"],
            "final_collapsed": rep["final"]["collapsed"], "selected_step": rep["selection"]["selected_step"],
            "feasible": rep["selection"]["feasible"]}


def main():
    os.makedirs(ROOT, exist_ok=True)
    tasks = ([("lr2_ppo", sc, s) for sc in SCENARIOS for s in range(5)]
             + [("recurrent", sc, s) for sc in ("B3_drift", "B4_partial") for s in range(5)]
             + [("trust_lagrangian", "B2_heterogeneous", s) for s in range(5)])
    from concurrent.futures import ProcessPoolExecutor
    rows = []
    with ProcessPoolExecutor(max_workers=4) as ex:
        for r in ex.map(_task, tasks):
            rows.append(r); print(r, flush=True)
    json.dump({"rows": rows}, open(f"{ROOT}/lr_confirm.json", "w"), indent=2)
    print("saved", f"{ROOT}/lr_confirm.json")


if __name__ == "__main__":
    main()
