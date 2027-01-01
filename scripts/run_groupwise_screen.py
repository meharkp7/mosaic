"""Ablation screen: adv_groupwise=True vs confirm5 baseline (flag OFF), PPO
scorer lr=1e-3 (the operating point where the meta-advantage effect was
measured), B1 + B2, seeds 0-2, 50k, frozen selection protocol."""
from __future__ import annotations
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from concurrent.futures import ProcessPoolExecutor
from environment.environment import MosaicEnv
from environment.benchmark import SCENARIOS, evaluate
from environment.algorithms import PPOTrainer
from environment.checkpointing import train_with_selection


def task(t):
    sc, seed = t
    factory = lambda: PPOTrainer(lambda: MosaicEnv(SCENARIOS[sc]), mode="ppo", seed=seed, lr=0.001, adv_groupwise=True)
    tr, rep = train_with_selection(factory, sc, total_steps=50000, interval=10000,
                                   out_dir=f"experiments/policy_benchmark/gw_runs/{sc}_s{seed}", n_val=20)
    tb = evaluate(lambda o, e, r: tr.predict(o, e.action_masks()), sc, split="id_test", n_episodes=20)
    return {"scenario": sc, "seed": seed, "test_eng": tb["genuine_engagement_mean"], "test_trust": tb["trust_final_mean"],
            "final_collapsed": rep["final"]["collapsed"], "selected_step": rep["selection"]["selected_step"],
            "final_eng_val": rep["final"]["engagement"]}


def main():
    tasks = [(sc, s) for sc in ("B1_stationary", "B2_heterogeneous") for s in (0, 1, 2)]
    with ProcessPoolExecutor(max_workers=4) as ex:
        for r in ex.map(task, tasks):
            print("GW", r, flush=True)


if __name__ == "__main__":
    main()
