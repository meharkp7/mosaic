"""Phase 8: (1) critic_fix retest, 5 seeds, validation only, same adoption rule as
Phase 7 (>=+0.03 EV on BOTH B1 and B2, best-val eng drop >-0.05).
(2) Frozen budget scale 0.6 (Phase 7 preregistration), B2+B5, modes x critic_fix
crossed, 5 seeds, validation selection, test reported final+best.
The Phase-8 preregistration file is written BEFORE stage 2 touches test data.
"""
from __future__ import annotations
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np

ROOT = "experiments/phase8"


def _critic(task):
    scenario, fix, seed, steps = task
    from environment.environment import MosaicEnv
    from environment.benchmark import SCENARIOS
    from environment.algorithms import PPOTrainer
    from environment.checkpointing import train_with_selection
    import torch; torch.set_num_threads(1)
    factory = lambda: PPOTrainer(lambda: MosaicEnv(SCENARIOS[scenario]), mode="ppo", seed=seed, critic_fix=fix)
    tr, rep = train_with_selection(factory, scenario, total_steps=steps, interval=10000, n_val=20)
    evs = [d["explained_var_eng"] for d in tr.diagnostics[len(tr.diagnostics)//2:]]
    flags = [r["collapsed"] for r in rep["records"]]
    return {"scenario": scenario, "critic_fix": fix, "seed": seed, "ev_mean": float(np.mean(evs)),
            "best_val_eng": rep["best_validation"]["engagement"], "final_val_eng": rep["final"]["engagement"],
            "final_collapsed": rep["final"]["collapsed"], "ckpt_collapse_rate": float(np.mean(flags)),
            "collapse_events": int(sum(int(a != b) for a, b in zip(flags, flags[1:])))}


def _final(task):
    scenario, mode, fix, seed, steps = task
    from environment.environment import MosaicEnv
    from environment.benchmark import SCENARIOS, evaluate
    from environment.algorithms import PPOTrainer
    from environment.checkpointing import train_with_selection
    import torch; torch.set_num_threads(1)
    out_dir = os.path.join(ROOT, "runs", f"{scenario}_{mode}_fix{int(fix)}_s{seed}")
    factory = lambda: PPOTrainer(lambda: MosaicEnv(SCENARIOS[scenario]), mode=mode, seed=seed,
                                 budget_scale=0.6, critic_fix=fix)
    tr, rep = train_with_selection(factory, scenario, total_steps=steps, interval=10000, out_dir=out_dir, n_val=20)
    test = {}
    for kind, fname in (("final", "final.pt"), ("best", "best_validation.pt")):
        tr.net.load_state_dict(torch.load(os.path.join(out_dir, fname), weights_only=False)["net"])
        test[kind] = {s: {k: v for k, v in evaluate(lambda o, e, r: tr.predict(o, e.action_masks()), scenario, split=s, n_episodes=20).items() if not k.startswith("_")}
                      for s in ("id_test", "ood_test")}
    flags = [r["collapsed"] for r in rep["records"]]
    diag = tr.diagnostics[len(tr.diagnostics)//2:]
    return {"scenario": scenario, "mode": mode, "critic_fix": fix, "seed": seed,
            "final_collapsed": rep["final"]["collapsed"], "ckpt_collapse_rate": float(np.mean(flags)),
            "collapse_events": int(sum(int(a != b) for a, b in zip(flags, flags[1:]))),
            "ev_mean": float(np.mean([d["explained_var_eng"] for d in diag])),
            "entropy_mean": float(np.mean([d["entropy"] for d in diag])),
            "best_val_eng": rep["best_validation"]["engagement"], "records": rep["records"], "test": test}


def pool(fn, tasks, workers):
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=workers) as ex: return list(ex.map(fn, tasks))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--workers", type=int, default=4); ap.add_argument("--seeds", default="0,1,2,3,4")
    a = ap.parse_args(); seeds = [int(s) for s in a.seeds.split(",")]; os.makedirs(ROOT, exist_ok=True)

    print("=== Stage 1: critic_fix retest (5 seeds, validation only) ===", flush=True)
    crit = pool(_critic, [(sc, fix, s, a.steps) for sc in ("B1_stationary", "B2_heterogeneous")
                          for fix in (False, True) for s in seeds], a.workers)
    json.dump(crit, open(f"{ROOT}/critic_retest.json", "w"), indent=2)
    adopt = True
    for sc in ("B1_stationary", "B2_heterogeneous"):
        b = [r for r in crit if r["scenario"] == sc and not r["critic_fix"]]
        f = [r for r in crit if r["scenario"] == sc and r["critic_fix"]]
        d_ev = np.mean([r["ev_mean"] for r in f]) - np.mean([r["ev_mean"] for r in b])
        d_eng = np.mean([r["best_val_eng"] for r in f]) - np.mean([r["best_val_eng"] for r in b])
        print(f"  {sc}: dEV={d_ev:+.3f} dBestVal={d_eng:+.3f} collapse base={np.mean([r['final_collapsed'] for r in b]):.2f} fix={np.mean([r['final_collapsed'] for r in f]):.2f}", flush=True)
        adopt &= bool(d_ev >= 0.03 and d_eng > -0.05)
    print(f"  critic_fix adopted: {adopt}", flush=True)

    from environment.algorithms import COST_BUDGETS
    json.dump({"budget_scale_frozen_from_phase7": 0.6, "effective_budgets": (COST_BUDGETS * 0.6).tolist(),
               "critic_adoption_rule": ">=+0.03 EV on both B1 and B2 and best-val eng drop >-0.05 (validation only)",
               "critic_fix_adopted": bool(adopt), "crossed_factor_design": "modes x critic_fix(True/False) regardless of adoption",
               "test_evaluated_before_this_file": False}, open(f"{ROOT}/preregistration.json", "w"), indent=2)
    print("  preregistration frozen", flush=True)

    print("=== Stage 2: frozen 0.6, modes x critic_fix crossed (test) ===", flush=True)
    final = pool(_final, [(sc, m, fix, s, a.steps) for sc in ("B2_heterogeneous", "B5_shift")
                          for m in ("ppo", "lagrangian", "cvar", "adaptive") for fix in (False, True) for s in seeds], a.workers)
    from environment.algorithms import BASELINES
    from environment.benchmark import evaluate
    base = {}
    for sc in ("B2_heterogeneous", "B5_shift"):
        for name in ("greedy_engagement", "heuristic"):
            base[f"{sc}|{name}"] = {s: {k: v for k, v in evaluate(lambda o, e, r, fn=BASELINES[name]: fn(o, e, r), sc, split=s, n_episodes=20).items() if not k.startswith("_")}
                                    for s in ("id_test", "ood_test")}
    json.dump({"runs": final, "baselines": base, "critic_fix_adopted": bool(adopt)},
              open(f"{ROOT}/final_results.json", "w"), indent=2, default=float)
    for sc in ("B2_heterogeneous", "B5_shift"):
        for fix in (False, True):
            print(f"  {sc} fix={fix} id BEST: heur={base[f'{sc}|heuristic']['id_test']['genuine_engagement_mean']:.3f} " +
                  " ".join(f"{m}={np.mean([r['test']['best']['id_test']['genuine_engagement_mean'] for r in final if r['scenario']==sc and r['mode']==m and r['critic_fix']==fix]):.3f}"
                           f"(finalColl={np.mean([r['final_collapsed'] for r in final if r['scenario']==sc and r['mode']==m and r['critic_fix']==fix]):.1f})"
                           for m in ("ppo", "lagrangian", "cvar", "adaptive")), flush=True)
    print("PHASE8 COMPLETE")


if __name__ == "__main__": main()
