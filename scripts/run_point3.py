"""Point 3: budget sensitivity, corrected multi-policy stats, hacking
probes, cross-session retention."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from environment.environment import MosaicEnv
from environment.benchmark import SCENARIOS, evaluate, compare_policies_corrected, probe_subgroup_sacrifice, probe_termination_exploitation
from environment.algorithms import BASELINES, PPOTrainer
from environment.cross_session import run_cross_session

ROOT = "experiments/point3"; os.makedirs(ROOT, exist_ok=True)
out = {}

def p3a():
    res = {}
    for scale in (0.6, 1.0, 1.4):
        tr = PPOTrainer(lambda: MosaicEnv(SCENARIOS["B2_heterogeneous"]), mode="lagrangian", seed=0, budget_scale=scale)
        tr.train(total_steps=8192, rollout=512)
        r = evaluate(lambda o, e, rng, t=tr: t.predict(o, e.action_masks()), "B2_heterogeneous", n_episodes=15)
        res[str(scale)] = {"eng": r["genuine_engagement_mean"], "trust": r["trust_final_mean"],
                           "violation_max": float(max(r["violation_rate"])), "cost_mean": r["cost_mean"]}
        print(f"[P3a budget_scale={scale}] eng={r['genuine_engagement_mean']:.3f} trust={r['trust_final_mean']:.3f} maxviol={max(r['violation_rate']):.2f}")
    return res

def p3b():
    results = {n: evaluate(fn, "B2_heterogeneous", n_episodes=30) for n, fn in BASELINES.items()}
    corr = compare_policies_corrected(results, "heuristic")
    print(f"[P3b corrected vs heuristic] {json.dumps(corr, default=float)}")
    return {"engagement": {k: v["genuine_engagement_mean"] for k, v in results.items()}, "corrected": corr}

def p3c():
    fac = lambda: MosaicEnv(SCENARIOS["B2_heterogeneous"])
    res = {}
    for name in ("greedy_engagement", "heuristic", "random"):
        res[name] = {"subgroup": probe_subgroup_sacrifice(fac, BASELINES[name]),
                     "termination": probe_termination_exploitation(fac, BASELINES[name])}
        print(f"[P3c {name}] subgroup_pass={res[name]['subgroup']['passed']} term_pass={res[name]['termination']['passed']}")
    return res

def p3d():
    r = run_cross_session(BASELINES["heuristic"], n_users=10, n_sessions=3)
    print(f"[P3d] persistent eng_trend={r['persistent']['eng_trend']} fresh_last_trust={r['fresh']['trust_last']:.3f} persist_last_trust={r['persistent']['trust_last']:.3f}")
    return r

if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    for k, fn in {"p3a": p3a, "p3b": p3b, "p3c": p3c, "p3d": p3d}.items():
        if which in ("all", k): out[k] = fn()
    prev = json.load(open(f"{ROOT}/summary.json")) if os.path.exists(f"{ROOT}/summary.json") else {}
    prev.update(out); json.dump(prev, open(f"{ROOT}/summary.json", "w"), indent=2, default=float)
    print(f"wrote {ROOT}/summary.json")
