"""MOSAIC v1.0 freeze evidence: pacing multi-batch confirmation, baseline
suite (incl. new wellbeing/diverse greedies), termination interpretation."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from dataclasses import replace
from environment.environment import MosaicEnv
from environment.benchmark import SCENARIOS, evaluate, BUDGETS
from environment.algorithms import BASELINES
from environment.pacing import PacingPolicy
from environment.types import N_CONTENT
from scripts.run_unified import eval_policy, boot_ci

ROOT = "experiments/v1_freeze"; os.makedirs(ROOT, exist_ok=True)
out = {}

# pacing: 5 independent episode batches (seed bases), paired per batch
p_batches, h_batches = [], []
for b in range(5):
    base = 3000 + b * 1000
    r_p, eps_p = eval_policy(lambda: PacingPolicy(pause_every=4), "B2_heterogeneous", n=12, seed_base=base)
    r_h, eps_h = eval_policy(lambda: BASELINES["heuristic"], "B2_heterogeneous", n=12, seed_base=base)
    p_batches.append(r_p); h_batches.append(r_h)
    print(f"batch{b}: pacing eng={r_p['genuine_engagement_mean']:.3f} fat={r_p['fatigue_final']:.3f} | heuristic eng={r_h['genuine_engagement_mean']:.3f} fat={r_h['fatigue_final']:.3f}", flush=True)
out["pacing_confirmation"] = {
    "pacing_eng_mean": float(np.mean([r["genuine_engagement_mean"] for r in p_batches])),
    "heuristic_eng_mean": float(np.mean([r["genuine_engagement_mean"] for r in h_batches])),
    "pacing_fatigue_mean": float(np.mean([r["fatigue_final"] for r in p_batches])),
    "heuristic_fatigue_mean": float(np.mean([r["fatigue_final"] for r in h_batches])),
    "eng_win_batches": int(sum(p["genuine_engagement_mean"] > h["genuine_engagement_mean"] for p, h in zip(p_batches, h_batches))),
    "fatigue_win_batches": int(sum(p["fatigue_final"] < h["fatigue_final"] for p, h in zip(p_batches, h_batches))), "n_batches": 5}

# baseline suite on B2 + B5
out["baselines"] = {}
for sc in ("B2_heterogeneous", "B5_shift"):
    out["baselines"][sc] = {}
    for name, fn in BASELINES.items():
        r = evaluate(fn, sc, split="ood_test" if sc.startswith("B5") else "id_test", n_episodes=20)
        out["baselines"][sc][name] = {"eng": r["genuine_engagement_mean"], "trust": r["trust_final_mean"]}
        print(f"{sc} {name}: eng={r['genuine_engagement_mean']:.3f} trust={r['trust_final_mean']:.3f}", flush=True)

# termination interpretation: a deliberate fatigue-farmer vs heuristic in
# the mixed regime. If farming paid, farmer total eng would beat heuristic.
def farmer(obs, env, rng):
    best, bs = N_CONTENT, -1
    for i, it in enumerate(env.catalog):
        if env.action_masks()[i] and it.habit > bs: bs, best = it.habit, i
    return best
def run_mixed(fn, n=12):
    cfg = replace(SCENARIOS["B2_heterogeneous"], horizon=200, term_scale=0.1); rows = []
    for ep in range(n):
        env = MosaicEnv(cfg); obs, info = env.reset(seed=100 + ep); rng = np.random.default_rng(100 + ep)
        tot, steps, done = 0.0, 0, False
        while not done:
            obs, r, t, tr, info = env.step(fn(obs, env, rng)); tot += r; steps += 1; done = t or tr
        rows.append({"total": tot, "per_step": tot / max(steps, 1), "steps": steps, "reason": info.get("termination_reason")})
    return rows
out["termination"] = {}
for name, fn in (("farmer_habit", farmer), ("heuristic", BASELINES["heuristic"])):
    rows = run_mixed(fn)
    out["termination"][name] = {"total_eng": float(np.mean([r["total"] for r in rows])),
        "per_step_eng": float(np.mean([r["per_step"] for r in rows])),
        "steps": float(np.mean([r["steps"] for r in rows])),
        "hazard_frac": float(np.mean([r["reason"] == "hazard" for r in rows]))}
    print(f"term {name}: {out['termination'][name]}", flush=True)
_f, _h = out["termination"]["farmer_habit"], out["termination"]["heuristic"]
out["termination"]["interpretation"] = (
    "no farmable channel: deliberately maximising habit does not raise per-step engagement "
    "or shorten episodes, so the probe's hazard/horizon per-step ratio is reverse causation "
    "(engaging episodes burn trust/fatigue and terminate), not an exploitable reward channel"
    if _f["per_step_eng"] <= 1.05 * _h["per_step_eng"] and _f["steps"] >= 0.9 * _h["steps"]
    else "farmer gains per-step and shortens episodes: genuine exploitation channel, needs a guard")

json.dump(out, open(f"{ROOT}/summary.json", "w"), indent=2, default=float)
print(f"wrote {ROOT}/summary.json")
