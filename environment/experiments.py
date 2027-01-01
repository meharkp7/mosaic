"""Stage 06: experiment runner. One command reproduces a result:
  python -m environment.experiments --mode lagrangian --scenario B2_heterogeneous --steps 20000
Artefacts: experiments/results/<id>/{config,metrics,summary}.json/md (lean, no MLflow)."""
from __future__ import annotations
import argparse, json, os, time
import numpy as np
from environment.environment import MosaicEnv
from environment.algorithms import PPOTrainer, BASELINES
from environment.benchmark import SCENARIOS, evaluate, compare_policies


def run(mode="lagrangian", scenario="B2_heterogeneous", steps=20000, seed=0, out_root="experiments/results", select=True, n_val=20):
    cfg = SCENARIOS[scenario]
    env_fn = lambda: MosaicEnv(cfg)
    t0 = time.time()
    if select:
        # Validation checkpoint selection: the saved/evaluated trainer holds
        # the best-validation snapshot, not the final (possibly collapsed)
        # weights. See docs/consolidation_and_remaining.md item 2.
        from environment.checkpointing import train_with_selection
        trainer, report = train_with_selection(
            lambda: PPOTrainer(env_fn, mode=mode, seed=seed), scenario,
            total_steps=steps, interval=min(10000, max(steps // 4, 64)),
            n_val=n_val, rollout=1024)
        hist = report["records"]
    else:
        trainer = PPOTrainer(env_fn, mode=mode, seed=seed)
        report = None
        hist = trainer.train(total_steps=steps)
    exp_id = f"{scenario}_{mode}_s{seed}_{int(t0)}"
    out = os.path.join(out_root, exp_id); os.makedirs(out, exist_ok=True)
    ckpt = os.path.join(out, "checkpoint.pt"); trainer.save(ckpt)
    results = {}
    for name, fn in BASELINES.items():
        results[name] = evaluate(lambda o, e, r, f=fn: f(o, e, r), scenario, n_episodes=20)
    results[mode] = evaluate(lambda o, e, r: trainer.predict(o, e.action_masks()), scenario, n_episodes=20)
    table = compare_policies(results)
    clean = {k: {kk: vv for kk, vv in v.items() if not kk.startswith("_")} for k, v in results.items()}
    json.dump({"exp_id": exp_id, "mode": mode, "scenario": scenario, "scenario_hash": cfg.hash(),
               "seed": seed, "train_history_tail": hist[-3:], "comparison": table, "results": clean,
               "selection": (report["selection"] if report else None),
               "final_checkpoint": (report["final"] if report else None),
               "best_validation": (report["best_validation"] if report else None)},
              open(os.path.join(out, "metrics.json"), "w"), indent=2, default=float)
    with open(os.path.join(out, "summary.md"), "w") as f:
        f.write(f"# {exp_id}\n\n| policy | engagement (95% CI) | trust | worst-group | max violation |\n|---|---|---|---|---|\n")
        for k, v in table.items():
            f.write(f"| {k} | {v['engagement']:.3f} [{v['engagement_ci95'][0]:.3f},{v['engagement_ci95'][1]:.3f}] "
                    f"| {v['trust_final']:.3f} | {v['worst_group']:.3f} | {v['violation_rate_max']:.2f} |\n")
    print(open(os.path.join(out, "summary.md")).read()); print(f"artefacts -> {out}")
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("--mode", default="lagrangian",
        choices=["ppo", "lagrangian", "cvar", "adaptive"]); p.add_argument("--scenario", default="B2_heterogeneous",
        choices=list(SCENARIOS)); p.add_argument("--steps", type=int, default=20000); p.add_argument("--seed", type=int, default=0)
    a = p.parse_args(); run(a.mode, a.scenario, a.steps, a.seed)
