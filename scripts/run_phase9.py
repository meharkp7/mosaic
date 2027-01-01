"""Phase 9: pre-registered CVaR/adaptive inactivity ablation at frozen scale 0.6.
Primary criterion (validation only): final-checkpoint activity (not collapsed),
then final val engagement, then best-val engagement. One factor at a time vs
baseline (lam_lr=0.01, cvar_tail_mult=1.75). Winners confirmed at 5 seeds on test.
critic_fix stays OFF for cvar/adaptive (Phase 9 adoption covers ppo/lagrangian only).
"""
from __future__ import annotations
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np

ROOT = "experiments/phase9"
VARIANTS = {  # name -> PPOTrainer kwargs (OFAT vs baseline)
    "baseline": {},
    "lam_lr_0.003": {"lam_lr": 0.003},
    "lam_lr_0.03": {"lam_lr": 0.03},
    "tail_2.5": {"cvar_tail_mult": 2.5},
    "tail_1.25": {"cvar_tail_mult": 1.25},
}


def _screen(task):
    scenario, mode, variant, seed, steps = task
    from environment.environment import MosaicEnv
    from environment.benchmark import SCENARIOS
    from environment.algorithms import PPOTrainer
    from environment.checkpointing import train_with_selection
    import torch; torch.set_num_threads(1)
    factory = lambda: PPOTrainer(lambda: MosaicEnv(SCENARIOS[scenario]), mode=mode, seed=seed,
                                 budget_scale=0.6, critic_fix=False, **VARIANTS[variant])
    tr, rep = train_with_selection(factory, scenario, total_steps=steps, interval=10000, n_val=20)
    return {"scenario": scenario, "mode": mode, "variant": variant, "seed": seed,
            "final_collapsed": rep["final"]["collapsed"], "final_val_eng": rep["final"]["engagement"],
            "best_val_eng": rep["best_validation"]["engagement"], "lambda_final": tr.lam.tolist()}


def _confirm(task):
    scenario, mode, variant, seed, steps = task
    from environment.environment import MosaicEnv
    from environment.benchmark import SCENARIOS, evaluate
    from environment.algorithms import PPOTrainer
    from environment.checkpointing import train_with_selection
    import torch; torch.set_num_threads(1)
    out_dir = os.path.join(ROOT, "confirm", f"{scenario}_{mode}_{variant}_s{seed}")
    factory = lambda: PPOTrainer(lambda: MosaicEnv(SCENARIOS[scenario]), mode=mode, seed=seed,
                                 budget_scale=0.6, critic_fix=False, **VARIANTS[variant])
    tr, rep = train_with_selection(factory, scenario, total_steps=steps, interval=10000, out_dir=out_dir, n_val=20)
    test = {}
    for kind, fname in (("final", "final.pt"), ("best", "best_validation.pt")):
        tr.net.load_state_dict(torch.load(os.path.join(out_dir, fname), weights_only=False)["net"])
        test[kind] = {s: {k: v for k, v in evaluate(lambda o, e, r: tr.predict(o, e.action_masks()), scenario, split=s, n_episodes=20).items() if not k.startswith("_")}
                      for s in ("id_test", "ood_test")}
    return {"scenario": scenario, "mode": mode, "variant": variant, "seed": seed,
            "final_collapsed": rep["final"]["collapsed"], "test": test}


def pool(fn, tasks, workers):
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=workers) as ex: return list(ex.map(fn, tasks))


def pick_winner(rows):
    """Lowest final-collapse rate, then highest final val eng, then best val eng."""
    agg = {}
    for r in rows:
        agg.setdefault(r["variant"], []).append(r)
    scored = sorted(agg.items(), key=lambda kv: (np.mean([x["final_collapsed"] for x in kv[1]]),
                                                 -np.mean([x["final_val_eng"] for x in kv[1]]),
                                                 -np.mean([x["best_val_eng"] for x in kv[1]])))
    return scored[0][0], {k: {"collapse": float(np.mean([x["final_collapsed"] for x in v])),
                              "final_eng": float(np.mean([x["final_val_eng"] for x in v])),
                              "best_eng": float(np.mean([x["best_val_eng"] for x in v]))} for k, v in agg.items()}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--workers", type=int, default=4); a = ap.parse_args(); os.makedirs(ROOT, exist_ok=True)
    json.dump({"frozen_budget_scale": 0.6, "screen_seeds": [0, 1, 2], "confirm_seeds": [0, 1, 2, 3, 4],
               "primary_criterion": "final-checkpoint collapse rate on VALIDATION, then final val engagement, then best-val engagement",
               "variants": VARIANTS, "test_used_in_screening": False},
              open(f"{ROOT}/preregistration.json", "w"), indent=2)
    print("=== Stage A: screen (validation only) ===", flush=True)
    tasks = []
    for mode, variants in (("cvar", list(VARIANTS)), ("adaptive", ["baseline", "lam_lr_0.003", "lam_lr_0.03"])):
        tasks += [("B2_heterogeneous", mode, v, s, a.steps) for v in variants for s in (0, 1, 2)]
        tasks += [("B5_shift", mode, v, s, a.steps) for v in variants for s in (0, 1, 2)]
    screen = pool(_screen, tasks, a.workers)
    json.dump(screen, open(f"{ROOT}/screen.json", "w"), indent=2)
    winners = {}
    for mode in ("cvar", "adaptive"):
        for sc in ("B2_heterogeneous", "B5_shift"):
            w, table = pick_winner([r for r in screen if r["mode"] == mode and r["scenario"] == sc])
            winners[f"{sc}|{mode}"] = w
            print(f"  {sc} {mode}: winner={w} table={ {k: {kk: round(vv,2) for kk,vv in v.items()} for k,v in table.items()} }", flush=True)
    print("=== Stage B: confirm winners vs baseline at 5 seeds (test) ===", flush=True)
    ctasks = []
    for key, w in winners.items():
        sc, mode = key.split("|")
        for variant in dict.fromkeys(["baseline", w]):
            ctasks += [(sc, mode, variant, s, a.steps) for s in (0, 1, 2, 3, 4)]
    confirm = pool(_confirm, ctasks, a.workers)
    json.dump({"winners": winners, "runs": confirm}, open(f"{ROOT}/confirm.json", "w"), indent=2, default=float)
    for key in winners:
        sc, mode = key.split("|")
        for variant in dict.fromkeys(["baseline", winners[key]]):
            rows = [r for r in confirm if r["scenario"] == sc and r["mode"] == mode and r["variant"] == variant]
            print(f"  {sc} {mode} {variant}: finalColl={np.mean([r['final_collapsed'] for r in rows]):.2f} "
                  f"testBest_id={np.mean([r['test']['best']['id_test']['genuine_engagement_mean'] for r in rows]):.3f} "
                  f"testFinal_id={np.mean([r['test']['final']['id_test']['genuine_engagement_mean'] for r in rows]):.3f}", flush=True)
    print("PHASE9 COMPLETE")


if __name__ == "__main__": main()
