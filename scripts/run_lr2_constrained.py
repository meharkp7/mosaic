"""Constrained family at the adopted lr=2e-3 operating point (frozen protocol):
- lagrangian/cvar/adaptive scorer PPO, budget_scale=0.6 (frozen Phase-7 scale),
  lr=0.002 explicit, B2 + B5, seeds 0-4.
- recurrent PPO lr=0.002 explicit, B3 + B4 + B5, seeds 0-4.
Validation-only checkpoint selection; final checkpoints evaluated separately.
No reward/budget retuning. Artefact: experiments/policy_benchmark/lr2_constrained.json
"""
from __future__ import annotations
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from environment.environment import MosaicEnv
from environment.benchmark import SCENARIOS, evaluate
from environment.algorithms import PPOTrainer
from environment.checkpointing import train_with_selection

ROOT = "experiments/policy_benchmark"


def run_one(kind, scenario, seed, mode, arch):
    factory = lambda: PPOTrainer(lambda: MosaicEnv(SCENARIOS[scenario]), mode=mode, seed=seed,
                                 lr=0.002, arch=arch, budget_scale=0.6)
    out = f"{ROOT}/lr2_runs/{kind}_{scenario}_{mode}_{arch}_s{seed}"
    tr, rep = train_with_selection(factory, scenario, total_steps=50000, interval=10000, out_dir=out, n_val=20)
    split = "ood_test" if scenario.startswith("B5") else "id_test"
    fn = (lambda o, e, r: tr.predict_recurrent(o, e)) if arch == "recurrent" else (lambda o, e, r: tr.predict(o, e.action_masks()))
    tb = evaluate(fn, scenario, split=split, n_episodes=20)
    tr.net.load_state_dict(torch.load(os.path.join(out, "final.pt"))["net"])
    tf = evaluate(fn, scenario, split=split, n_episodes=20)
    return {"kind": kind, "scenario": scenario, "mode": mode, "arch": arch, "seed": seed, "split": split,
            "best_eng": tb["genuine_engagement_mean"], "best_trust": tb["trust_final_mean"],
            "best_worst": tb["worst_group_engagement"],
            "final_eng": tf["genuine_engagement_mean"], "final_trust": tf["trust_final_mean"],
            "final_collapsed": rep["final"]["collapsed"], "selected_step": rep["selection"]["selected_step"],
            "feasible": rep["selection"]["feasible"]}


def _wrap(t):
    kind, scenario, seed = t
    if kind == "constrained":
        mode = {"lagrangian": "lagrangian", "cvar": "cvar", "adaptive": "adaptive"}[scenario[1]]
        return run_one(kind, scenario[0], seed, mode, "scorer")
    return run_one(kind, scenario, seed, "ppo", "recurrent")


def main():
    tasks = ([("constrained", (sc, m), s) for sc in ("B2_heterogeneous", "B5_shift")
              for m in ("lagrangian", "cvar", "adaptive") for s in range(5)]
             + [("recurrent2", sc, s) for sc in ("B3_drift", "B4_partial", "B5_shift") for s in range(5)])
    from concurrent.futures import ProcessPoolExecutor
    rows = []
    with ProcessPoolExecutor(max_workers=4) as ex:
        for r in ex.map(_wrap, tasks):
            rows.append(r); print(r, flush=True)
    json.dump({"rows": rows}, open(f"{ROOT}/lr2_constrained.json", "w"), indent=2)
    print("saved", f"{ROOT}/lr2_constrained.json")


if __name__ == "__main__":
    main()
