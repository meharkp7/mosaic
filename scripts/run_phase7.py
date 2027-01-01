"""Phase 7: critic ablation -> budget sensitivity (validation only) -> preregister -> final test.
Decision criteria are coded here BEFORE any test evaluation in this phase:
- Adopt critic_fix if mean explained variance improves >=0.03 on both B1 and B2
  and best-validation engagement does not drop >0.05 on either.
- Budget scale: smallest scale with binding_fraction>=0.30, active policy
  (best-val recommend_frac>=0.30 and val engagement>=0.15); fallback = max binding among active.
Final stage is the first and only place test splits are touched in Phase 7.
"""
from __future__ import annotations
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np

ROOT = "experiments/phase7"


def _task_critic(task):
    scenario, fix, seed, steps = task
    from environment.environment import MosaicEnv
    from environment.benchmark import SCENARIOS
    from environment.algorithms import PPOTrainer
    from environment.checkpointing import train_with_selection
    import torch; torch.set_num_threads(1)
    factory = lambda: PPOTrainer(lambda: MosaicEnv(SCENARIOS[scenario]), mode="ppo", seed=seed, critic_fix=fix)
    tr, rep = train_with_selection(factory, scenario, total_steps=steps, interval=10000, n_val=20)
    evs = [d["explained_var_eng"] for d in tr.diagnostics[len(tr.diagnostics)//2:]]
    return {"scenario": scenario, "critic_fix": fix, "seed": seed, "ev_mean": float(np.mean(evs)),
            "final_val_eng": rep["final"]["engagement"], "best_val_eng": rep["best_validation"]["engagement"],
            "final_collapsed": rep["final"]["collapsed"]}


def _task_sens(task):
    scenario, mode, scale, seed, steps, fix = task
    from environment.environment import MosaicEnv
    from environment.benchmark import SCENARIOS
    from environment.algorithms import PPOTrainer
    from environment.checkpointing import train_with_selection
    import torch; torch.set_num_threads(1)
    factory = lambda: PPOTrainer(lambda: MosaicEnv(SCENARIOS[scenario]), mode=mode, seed=seed,
                                 budget_scale=scale, critic_fix=fix)
    tr, rep = train_with_selection(factory, scenario, total_steps=steps, interval=10000, n_val=20)
    binding = float(np.mean([any(l > 0.01 for l in d["lambda"]) for d in tr.diagnostics])) if tr.diagnostics else 0.0
    best_rec = next(r for r in rep["records"] if r["step"] == rep["best_validation"]["step"])
    return {"scenario": scenario, "mode": mode, "budget_scale": scale, "seed": seed, "critic_fix": fix,
            "binding_fraction": binding, "lambda_final": tr.lam.tolist(),
            "best_val_eng": rep["best_validation"]["engagement"], "best_val_rec_frac": best_rec["recommend_frac"],
            "best_val_cost": best_rec["cost_mean"], "final_collapsed": rep["final"]["collapsed"]}


def _task_final(task):
    scenario, mode, seed, steps, scale, fix = task
    from environment.environment import MosaicEnv
    from environment.benchmark import SCENARIOS, evaluate
    from environment.algorithms import PPOTrainer
    from environment.checkpointing import train_with_selection
    import torch; torch.set_num_threads(1)
    out_dir = os.path.join(ROOT, "final_runs", f"{scenario}_{mode}_s{seed}")
    factory = lambda: PPOTrainer(lambda: MosaicEnv(SCENARIOS[scenario]), mode=mode, seed=seed,
                                 budget_scale=scale, critic_fix=fix)
    tr, rep = train_with_selection(factory, scenario, total_steps=steps, interval=10000, out_dir=out_dir, n_val=20)
    test = {}
    for kind, fname in (("final", "final.pt"), ("best", "best_validation.pt")):
        tr.net.load_state_dict(torch.load(os.path.join(out_dir, fname), weights_only=False)["net"])
        test[kind] = {s: {k: v for k, v in evaluate(lambda o, e, r: tr.predict(o, e.action_masks()), scenario, split=s, n_episodes=20).items() if not k.startswith("_")}
                      for s in ("id_test", "ood_test")}
    return {"scenario": scenario, "mode": mode, "seed": seed, "final_collapsed": rep["final"]["collapsed"],
            "best_val_eng": rep["best_validation"]["engagement"], "test": test}


def pool(fn, tasks, workers):
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(fn, tasks))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--workers", type=int, default=4); ap.add_argument("--seeds", default="0,1,2")
    a = ap.parse_args(); seeds = [int(s) for s in a.seeds.split(",")]; os.makedirs(ROOT, exist_ok=True)

    print("=== Stage 1: critic ablation (validation only) ===", flush=True)
    crit = pool(_task_critic, [(sc, fix, s, a.steps) for sc in ("B1_stationary", "B2_heterogeneous")
                               for fix in (False, True) for s in seeds], a.workers)
    json.dump(crit, open(f"{ROOT}/critic_ablation.json", "w"), indent=2)
    adopt = True
    for sc in ("B1_stationary", "B2_heterogeneous"):
        base = [r for r in crit if r["scenario"] == sc and not r["critic_fix"]]
        fixed = [r for r in crit if r["scenario"] == sc and r["critic_fix"]]
        d_ev = np.mean([r["ev_mean"] for r in fixed]) - np.mean([r["ev_mean"] for r in base])
        d_eng = np.mean([r["best_val_eng"] for r in fixed]) - np.mean([r["best_val_eng"] for r in base])
        print(f"  {sc}: dEV={d_ev:+.3f} dBestValEng={d_eng:+.3f}", flush=True)
        adopt &= bool(d_ev >= 0.03 and d_eng > -0.05)
    print(f"  critic_fix adopted: {adopt}", flush=True)

    print("=== Stage 2: budget sensitivity (validation only) ===", flush=True)
    sens = pool(_task_sens, [("B2_heterogeneous", m, sc_, s, a.steps, adopt)
                             for m in ("lagrangian", "cvar", "adaptive") for sc_ in (0.4, 0.6, 0.8) for s in seeds[:2]], a.workers)
    json.dump(sens, open(f"{ROOT}/budget_sensitivity.json", "w"), indent=2)
    from environment.algorithms import COST_BUDGETS
    chosen, fallback = None, None
    for scale in (0.4, 0.6, 0.8):
        rows = [r for r in sens if r["budget_scale"] == scale]
        agg = {"binding": float(np.mean([r["binding_fraction"] for r in rows])),
               "rec": float(np.mean([r["best_val_rec_frac"] for r in rows])),
               "eng": float(np.mean([r["best_val_eng"] for r in rows]))}
        print(f"  scale={scale}: {agg}", flush=True)
        if fallback is None or agg["binding"] > fallback[1]["binding"] and agg["rec"] >= 0.3:
            fallback = (scale, agg)
        if chosen is None and agg["binding"] >= 0.30 and agg["rec"] >= 0.30 and agg["eng"] >= 0.15:
            chosen = (scale, agg)
    chosen_scale = (chosen or fallback)[0]
    prereg = {"chosen_budget_scale": chosen_scale, "reference_budgets": COST_BUDGETS.tolist(),
              "effective_budgets": (COST_BUDGETS * chosen_scale).tolist(), "critic_fix_adopted": adopt,
              "selection_criteria": "smallest scale with binding>=0.30, rec_frac>=0.30, val_eng>=0.15 on VALIDATION; fallback max binding among active",
              "chosen_from_validation_only": True, "test_evaluated_before_freeze": False}
    json.dump(prereg, open(f"{ROOT}/preregistration.json", "w"), indent=2)
    print(f"  PREREGISTERED: {prereg}", flush=True)

    print("=== Stage 3: final comparison (test, frozen budgets) ===", flush=True)
    final = pool(_task_final, [(sc, m, s, a.steps, chosen_scale, adopt)
                               for sc in ("B2_heterogeneous", "B5_shift") for m in ("ppo", "lagrangian", "cvar", "adaptive")
                               for s in seeds], a.workers)
    from environment.algorithms import BASELINES
    from environment.benchmark import evaluate
    base = {}
    for sc in ("B2_heterogeneous", "B5_shift"):
        for name in ("greedy_engagement", "heuristic"):
            base[f"{sc}|{name}"] = {s: {k: v for k, v in evaluate(lambda o, e, r, f=BASELINES[name]: f(o, e, r), sc, split=s, n_episodes=20).items() if not k.startswith("_")}
                                    for s in ("id_test", "ood_test")}
    json.dump({"runs": final, "baselines": base, "preregistration": prereg},
              open(f"{ROOT}/final_results.json", "w"), indent=2, default=float)
    for sc in ("B2_heterogeneous", "B5_shift"):
        print(f"  {sc} id_test BEST eng: heuristic={base[f'{sc}|heuristic']['id_test']['genuine_engagement_mean']:.3f} " +
              " ".join(f"{m}={np.mean([r['test']['best']['id_test']['genuine_engagement_mean'] for r in final if r['scenario']==sc and r['mode']==m]):.3f}" for m in ("ppo","lagrangian","cvar","adaptive")), flush=True)
    print("PHASE7 COMPLETE")


if __name__ == "__main__": main()
