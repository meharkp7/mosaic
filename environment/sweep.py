"""Multi-mode, multi-seed, multi-scenario sweep.
Baselines evaluated once per scenario; each (mode, seed) trains fresh.
Usage: python -m environment.sweep --steps 20000 --seeds 0,1 --scenarios B1_stationary,B2_heterogeneous
"""
from __future__ import annotations
import argparse, json, os, time
import numpy as np
from environment.environment import MosaicEnv
from environment.algorithms import PPOTrainer, BASELINES
from environment.benchmark import SCENARIOS, evaluate


def run_sweep(scenarios, modes, seeds, steps=20000, n_eval=20, out_root="experiments/sweep", budget_scales=(1.0,)):
    os.makedirs(out_root, exist_ok=True)
    all_rows = {}
    for sc in scenarios:
        cfg = SCENARIOS[sc]
        print(f"\n=== {sc} ===", flush=True)
        split = "ood_test" if sc.startswith("B5") else "id_test"  # B5 must actually shift P_phi at eval
        base = {}
        for name, fn in BASELINES.items():
            base[name] = evaluate(lambda o, e, r, f=fn: f(o, e, r), sc, split=split, n_episodes=n_eval)
        all_rows[sc] = {"baselines": {k: _clean(v) for k, v in base.items()}, "modes": {}}
        for mode in modes:
          for scale in budget_scales:
            per_seed = []
            for seed in seeds:
                t0 = time.time()
                # Validation checkpoint selection (as in experiments.run):
                # evaluate the best-validation snapshot, not final weights.
                from environment.checkpointing import train_with_selection
                tr, rep = train_with_selection(
                    lambda s=seed, sc_=scale: PPOTrainer(lambda: MosaicEnv(cfg), mode=mode, seed=s, budget_scale=sc_),
                    sc, total_steps=steps, interval=min(10000, max(steps // 4, 64)),
                    n_val=10, rollout=1024)
                res = evaluate(lambda o, e, r: tr.predict(o, e.action_masks()), sc, split=split, n_episodes=n_eval)
                res["selected_step"] = rep["selection"]["selected_step"]
                res["final_collapsed"] = rep["final"]["collapsed"]
                res["best_validation_engagement"] = rep["best_validation"]["engagement"]
                per_seed.append(_clean(res))
                print(f"  {mode}@{scale} seed={seed} eng={res['genuine_engagement_mean']:.3f} "
                      f"trust={res['trust_final_mean']:.3f} worst={res['worst_group_engagement']:.3f} "
                      f"maxviol={max(res['violation_rate']):.2f} ({time.time()-t0:.0f}s)", flush=True)
            all_rows[sc]["modes"][f"{mode}@{scale}"] = _agg(per_seed)
    path = os.path.join(out_root, f"sweep_{int(time.time())}.json")
    json.dump(all_rows, open(path, "w"), indent=2)
    print(f"\nsaved -> {path}")
    _print_table(all_rows)
    return path


def _clean(r):
    return {k: v for k, v in r.items() if not k.startswith("_")}

def _agg(rows):
    keys = ["genuine_engagement_mean", "trust_final_mean", "worst_group_engagement"]
    out = {f"{k}": float(np.mean([r[k] for r in rows])) for k in keys}
    out.update({f"{k}_std": float(np.std([r[k] for r in rows])) for k in keys})
    out["violation_rate_max"] = float(np.mean([max(r["violation_rate"]) for r in rows]))
    out["cvar_cost_max"] = float(np.mean([max(r["cvar_cost"]) for r in rows]))
    out["per_seed"] = rows
    return out

def _print_table(all_rows):
    for sc, data in all_rows.items():
        print(f"\n## {sc}\n| policy | engagement | trust | worst-group | max violation |")
        print("|---|---|---|---|---|")
        for k, v in data["baselines"].items():
            print(f"| {k} | {v['genuine_engagement_mean']:.3f} | {v['trust_final_mean']:.3f} | {v['worst_group_engagement']:.3f} | {max(v['violation_rate']):.2f} |")
        for k, v in data["modes"].items():
            print(f"| {k} | {v['genuine_engagement_mean']:.3f}±{v['genuine_engagement_mean_std']:.3f} | {v['trust_final_mean']:.3f} | {v['worst_group_engagement']:.3f} | {v['violation_rate_max']:.2f} |")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--seeds", default="0,1")
    p.add_argument("--scenarios", default=",".join(SCENARIOS))
    p.add_argument("--modes", default="ppo,lagrangian,cvar,adaptive")
    p.add_argument("--budget-scales", default="1.0")
    a = p.parse_args()
    run_sweep(a.scenarios.split(","), a.modes.split(","), [int(s) for s in a.seeds.split(",")], a.steps, budget_scales=tuple(float(x) for x in a.budget_scales.split(",")))
