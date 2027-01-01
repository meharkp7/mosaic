"""Debiased intrinsic-preference estimator evaluation.
Cells: natural factorial (nodrift/drift x heuristic, matched seeds 9000) and
a forced long-exposure DIAGNOSTIC (96 steps) where induced shift is large
enough for inversion to have signal. Compare: tracking current estimate vs
debiased intrinsic estimate, both scored against pref0 (intrinsic) — and
tracking also scored against current latent pref (its actual target).
"""
from __future__ import annotations
import dataclasses, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from environment.environment import MosaicEnv
from environment.benchmark import SCENARIOS
from environment.algorithms import BASELINES
from environment.causal_controller import make_belief

ROOT = "experiments/debiased"; SEED = 9000
NODRIFT = dataclasses.replace(SCENARIOS["B2_heterogeneous"], name="B2_nodrift", drift_rate=0.0, abrupt_at=-1)
DRIFT = dataclasses.replace(SCENARIOS["B3_drift"], name="B3_drift_on")


def run(scenario, ep, horizon=None):
    belief = make_belief("debiased", 12, seed=ep)
    env = MosaicEnv(scenario); obs, info = env.reset(seed=SEED + ep)
    rng = np.random.default_rng(SEED + ep); prev = None; done = False; step = 0
    while not done:
        if prev is not None: belief.advance(prev[0], prev[1], env._history_topics, obs)
        a = BASELINES["heuristic"](obs, env, rng); item = env.catalog[a] if a < 24 else None
        obs, _, t, tr, info = env.step(a); prev = (a, item); step += 1
        done = (step >= horizon) if horizon else (t or tr)
    return {"pref0": env.params.pref0, "pref_final": env.state.pref,
            "est_current": belief.pref_estimate(), "est_intrinsic": belief.intrinsic_estimate(),
            "induced_true": float(np.linalg.norm(env.state.pref - env.params.pref0))}


def cell(scenario, label, horizon=None, n=10):
    rows = [run(scenario, ep, horizon) for ep in range(n)]
    out = {"err_intrinsic_tracking": float(np.mean([np.linalg.norm(r["est_current"] - r["pref0"]) for r in rows])),
           "err_intrinsic_debiased": float(np.mean([np.linalg.norm(r["est_intrinsic"] - r["pref0"]) for r in rows])),
           "err_current_tracking": float(np.mean([np.linalg.norm(r["est_current"] - r["pref_final"]) for r in rows])),
           "true_induced_shift": float(np.mean([r["induced_true"] for r in rows]))}
    print(f"{label}: { {k: round(v,3) for k,v in out.items()} }", flush=True)
    return out


def main():
    os.makedirs(ROOT, exist_ok=True); res = {}
    res["natural_nodrift"] = cell(NODRIFT, "natural nodrift (heuristic)")
    res["natural_drift"] = cell(DRIFT, "natural drift (heuristic)")
    res["forced96_nodrift"] = cell(NODRIFT, "DIAGNOSTIC forced-96 nodrift", horizon=96)
    res["forced96_drift"] = cell(DRIFT, "DIAGNOSTIC forced-96 drift", horizon=96)
    json.dump(res, open(f"{ROOT}/summary.json", "w"), indent=2)
    print(f"-> {ROOT}/summary.json")


if __name__ == "__main__": main()
