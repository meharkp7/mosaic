"""Phase 4 entropy ablation + Phase 5 PBRS ablation.
One factor at a time vs baseline (ent=0.01 constant, no shaping).
Every run reports final AND validation-selected checkpoint (Phase 3).
Usage: python scripts/run_entropy_ablation.py
"""
from __future__ import annotations
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from environment.environment import MosaicEnv
from environment.benchmark import SCENARIOS
from environment.algorithms import PPOTrainer
from environment.checkpointing import train_with_selection

CONFIGS = [
    ("baseline_ent0.01", {"ent_coef": 0.01, "ent_schedule": "constant"}),
    ("high_ent0.03", {"ent_coef": 0.03, "ent_schedule": "constant"}),
    ("schedule_ent0.03_linear", {"ent_coef": 0.03, "ent_schedule": "linear"}),
    ("pbrs_satisfaction", {"ent_coef": 0.01, "ent_schedule": "constant", "shaping": "pb_satisfaction"}),
]

def main(steps=50000):
    results = {}
    for name, kw in CONFIGS:
        for seed in (0, 1):
            print(f"\n### {name} seed={seed}", flush=True)
            factory = lambda kw=kw, seed=seed: PPOTrainer(
                lambda: MosaicEnv(SCENARIOS["B2_heterogeneous"]), mode="ppo", seed=seed, **kw)
            _, rep = train_with_selection(factory, "B2_heterogeneous", total_steps=steps, interval=10000,
                                          out_dir=f"experiments/stability/{name}_s{seed}", n_val=20)
            results[f"{name}_s{seed}"] = rep
            print(f"  FINAL eng={rep['final']['engagement']:.3f} collapsed={rep['final']['collapsed']} | "
                  f"BEST@{rep['best_validation']['step']} eng={rep['best_validation']['engagement']:.3f} feasible={rep['selection']['feasible']}")
    json.dump(results, open("experiments/stability_summary.json", "w"), indent=2, default=float)
    print("\n=== SUMMARY (final vs best-validation) ===")
    for k, v in results.items():
        print(f"{k:28s} final={v['final']['engagement']:.3f} (collapsed={v['final']['collapsed']})  "
              f"best={v['best_validation']['engagement']:.3f}@{v['best_validation']['step']}  ckpt_collapse_rate={v['collapse_rate_checkpoints']:.2f}")

if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 50000)
