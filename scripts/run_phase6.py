"""MOSAIC Phase 6 runner. Resumable: completed per-run JSONs are skipped.
Stages: baselines | main (4 RL modes, ent 0.03, 5 seeds, B1-B5) | ablation (PPO ent 0.01, B2/B4/B5).
Each RL run: train_with_selection (val-only selection), then test-evaluate FINAL and
BEST checkpoints separately on id_test + ood_test. Test data never selects checkpoints.
Usage: python scripts/run_phase6.py --steps 50000 --workers 4 [--stage main]
"""
from __future__ import annotations
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np

ROOT = "experiments/phase6"
SCEN = ["B1_stationary", "B2_heterogeneous", "B3_drift", "B4_partial", "B5_shift"]
MODES = ["ppo", "lagrangian", "cvar", "adaptive"]


def _eval_split(trainer, scenario, split, n=20):
    from environment.benchmark import evaluate
    return evaluate(lambda o, e, r: trainer.predict(o, e.action_masks()), scenario, split=split, n_episodes=n)


def _clean(r):
    return {k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in r.items() if not k.startswith("_")}


def run_one(task):
    scenario, mode, seed, ent, steps = task
    from environment.environment import MosaicEnv
    from environment.benchmark import SCENARIOS
    from environment.algorithms import PPOTrainer
    from environment.checkpointing import train_with_selection
    import torch; torch.set_num_threads(1)
    tag = f"{scenario}_{mode}_ent{ent}_s{seed}"
    out_dir = os.path.join(ROOT, "runs", tag)
    done_file = os.path.join(out_dir, "run.json")
    if os.path.exists(done_file):
        return tag, "skipped"
    os.makedirs(out_dir, exist_ok=True)
    factory = lambda: PPOTrainer(lambda: MosaicEnv(SCENARIOS[scenario]), mode=mode, seed=seed, ent_coef=ent)
    trainer, report = train_with_selection(factory, scenario, total_steps=steps, interval=10000,
                                           out_dir=out_dir, n_val=20)
    import torch as _t
    test = {}
    for kind, fname in (("final", "final.pt"), ("best", "best_validation.pt")):
        trainer.net.load_state_dict(_t.load(os.path.join(out_dir, fname), weights_only=False)["net"])
        test[kind] = {split: _clean(_eval_split(trainer, scenario, split)) for split in ("id_test", "ood_test")}
    # collapse/recovery events from checkpoint record sequence
    flags = [r["collapsed"] for r in report["records"]]
    events = sum(int(a != b) for a, b in zip(flags, flags[1:]))
    result = {"tag": tag, "scenario": scenario, "mode": mode, "seed": seed, "ent_coef": ent, "steps": steps,
              "selection": report["selection"], "checkpoint_records": report["records"],
              "final_validation": report["final"], "best_validation": report["best_validation"],
              "ckpt_collapse_rate": report["collapse_rate_checkpoints"], "collapse_recovery_events": events,
              "diagnostics_tail": trainer.diagnostics[-5:], "diagnostics_mean": _diag_mean(trainer.diagnostics),
              "test": test}
    json.dump(result, open(done_file, "w"), indent=2, default=float)
    return tag, f"final_eng={test['final']['id_test']['genuine_engagement_mean']:.3f} best_eng={test['best']['id_test']['genuine_engagement_mean']:.3f}"


def _diag_mean(diags):
    if not diags: return {}
    keys = ["entropy", "approx_kl", "clip_frac", "actor_loss", "critic_loss", "grad_norm", "explained_var_eng"]
    return {k: float(np.mean([d[k] for d in diags])) for k in keys}


def baselines():
    from environment.algorithms import BASELINES
    from environment.benchmark import evaluate
    out = {}
    for sc in SCEN:
        for name, fn in BASELINES.items():
            if name not in ("greedy_engagement", "heuristic"): continue
            out[f"{sc}_{name}"] = {split: _clean(evaluate(lambda o, e, r, f=fn: f(o, e, r), sc, split=split, n_episodes=20))
                                  for split in ("id_test", "ood_test")}
    json.dump(out, open(os.path.join(ROOT, "baselines.json"), "w"), indent=2, default=float)
    print("baselines done", flush=True)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--steps", type=int, default=50000)
    ap.add_argument("--workers", type=int, default=4); ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--stage", default="all", choices=["all", "main", "ablation", "baselines"])
    a = ap.parse_args(); os.makedirs(ROOT, exist_ok=True)
    seeds = [int(s) for s in a.seeds.split(",")]
    if a.stage in ("all", "baselines"): baselines()
    tasks = []
    if a.stage in ("all", "main"):
        tasks += [(sc, m, s, 0.03, a.steps) for sc in SCEN for m in MODES for s in seeds]
    if a.stage in ("all", "ablation"):
        tasks += [(sc, "ppo", s, 0.01, a.steps) for sc in ("B2_heterogeneous", "B4_partial", "B5_shift") for s in seeds]
    print(f"{len(tasks)} RL tasks, steps={a.steps}, workers={a.workers}", flush=True)
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        for tag, msg in ex.map(run_one, tasks):
            print(f"  {tag}: {msg}", flush=True)
    print("STAGE COMPLETE")


if __name__ == "__main__": main()
