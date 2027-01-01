"""Adaptive-PPO collapse probe: does validation checkpoint selection
(environment.checkpointing.train_with_selection) rescue the final-checkpoint
collapse reported for adaptive mode, and how does the selected policy compare
with the heuristic on held-out id_test episodes?

Usage: python scripts/run_adaptive_selection_probe.py [steps] [seeds]
Artefact: experiments/adaptive_selection/probe.json
"""
import json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from environment.environment import MosaicEnv
from environment.benchmark import SCENARIOS, evaluate
from environment.algorithms import PPOTrainer, BASELINES
from environment.checkpointing import train_with_selection

SCENARIO = "B2_heterogeneous"


def main(steps=10240, seeds=(0, 1)):
    cfg = SCENARIOS[SCENARIO]
    rows = []
    for seed in seeds:
        t0 = time.time()
        factory = lambda s=seed: PPOTrainer(lambda: MosaicEnv(cfg), mode="adaptive", seed=s)
        tr, rep = train_with_selection(factory, SCENARIO, total_steps=steps,
                                       interval=max(steps // 4, 512), n_val=20, rollout=512)
        test = evaluate(lambda o, e, r: tr.predict(o, e.action_masks()), SCENARIO,
                        split="id_test", n_episodes=20)
        rows.append({"seed": seed, "secs": round(time.time() - t0, 1),
                     "final": rep["final"], "best_validation": rep["best_validation"],
                     "selection": rep["selection"],
                     "collapse_rate_checkpoints": rep["collapse_rate_checkpoints"],
                     "selected_test_engagement": test["genuine_engagement_mean"],
                     "selected_test_trust": test["trust_final_mean"]})
        print(f"seed={seed} final_eng={rep['final']['engagement']:.3f} "
              f"final_collapsed={rep['final']['collapsed']} "
              f"best_eng={rep['best_validation']['engagement']:.3f} "
              f"test_eng={test['genuine_engagement_mean']:.3f}", flush=True)
    heur = evaluate(BASELINES["heuristic"], SCENARIO, split="id_test", n_episodes=20)
    out = {"scenario": SCENARIO, "steps": steps, "mode": "adaptive", "rows": rows,
           "heuristic_test": {"engagement": heur["genuine_engagement_mean"],
                              "trust": heur["trust_final_mean"]},
           "mean_final_collapsed": float(np.mean([r["final"]["collapsed"] for r in rows])),
           "mean_selected_test_engagement": float(np.mean([r["selected_test_engagement"] for r in rows]))}
    os.makedirs("experiments/adaptive_selection", exist_ok=True)
    json.dump(out, open("experiments/adaptive_selection/probe.json", "w"), indent=2, default=float)
    print(f"heuristic test eng={heur['genuine_engagement_mean']:.3f} "
          f"trust={heur['trust_final_mean']:.3f}")
    print("wrote experiments/adaptive_selection/probe.json")
    return out


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 10240,
         tuple(int(s) for s in sys.argv[2].split(",")) if len(sys.argv) > 2 else (0, 1))
