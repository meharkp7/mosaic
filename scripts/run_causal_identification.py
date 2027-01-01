"""Causal preference identification study. Seed namespace 9000.
Part 1 (factorial): drift {off,on} x exposure {pause-only, heuristic}, matched
users. Estimand: induced shift = matched final-pref distance (recommend vs
pause); intrinsic recovery = belief error vs pref0 (the user's ORIGINAL
preferences) separately from current-pref error.
Part 2: EIG probing vs passive heuristic, exploitative causal controller,
frozen disagreement probing — NATURAL episodes only (no forced exposure).
"""
from __future__ import annotations
import dataclasses, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from environment.environment import MosaicEnv
from environment.benchmark import SCENARIOS
from environment.algorithms import BASELINES
from environment.causal_controller import make_belief, CausalController
from environment.probing import ActiveProbingPolicy
from environment.eig_probing import EIGProbingPolicy

ROOT = "experiments/causal_identification"; SEED = 9000
NODRIFT = dataclasses.replace(SCENARIOS["B2_heterogeneous"], name="B2_nodrift", drift_rate=0.0, abrupt_at=-1)
DRIFT = dataclasses.replace(SCENARIOS["B3_drift"], name="B3_drift_on")


def run_episode(scenario, driver, ep, belief_kind="tracking"):
    """Returns final latent/intrinsic prefs, belief estimate, behavioural totals."""
    env = MosaicEnv(scenario); obs, info = env.reset(seed=SEED + ep)
    rng = np.random.default_rng(SEED + ep)
    belief = make_belief(belief_kind, 12, seed=ep)
    prev = None; eng = 0.0; trust0 = env.state.trust
    done = False
    while not done:
        if prev is not None and driver == "heuristic":
            belief.advance(prev[0], prev[1], env._history_topics, obs)
        if driver == "pause": a = 26
        elif driver == "heuristic": a = BASELINES["heuristic"](obs, env, rng)
        elif driver == "exploit": a = driver_obj(obs, env, rng); belief = driver_obj.belief
        elif driver == "disagree": a = driver_obj(obs, env, rng); belief = driver_obj.belief
        elif driver == "eig": a = driver_obj(obs, env, rng); belief = driver_obj.belief
        item = env.catalog[a] if a < 24 else None
        obs, r, t, tr, info = env.step(a); eng += r; prev = (a, item); done = t or tr
    est = belief.pref_estimate() if hasattr(belief, "pref_estimate") else np.average(
        np.stack([s.pref for _, s in belief.particles]), axis=0, weights=belief.weights)
    return {"pref_final": env.state.pref, "pref0": env.params.pref0, "est": np.asarray(est),
            "engagement": eng, "trust_loss": float(trust0 - env.state.trust),
            "fatigue": float(env.state.fatigue), "steps": env.state.step}


driver_obj = None

def factorial():
    out = {}
    finals = {}
    for dname, sc in (("nodrift", NODRIFT), ("drift", DRIFT)):
        for driver in ("pause", "heuristic"):
            rows = [run_episode(sc, driver, ep) for ep in range(10)]
            finals[(dname, driver)] = np.stack([r["pref_final"] for r in rows])
            out[f"{dname}|{driver}"] = {
                "err_vs_intrinsic_pref0": float(np.mean([np.linalg.norm(r["est"] - r["pref0"]) for r in rows])),
                "err_vs_current_pref": float(np.mean([np.linalg.norm(r["est"] - r["pref_final"]) for r in rows])),
                "pref_moved_from_origin": float(np.mean([np.linalg.norm(r["pref_final"] - r["pref0"]) for r in rows])),
                "engagement": float(np.mean([r["engagement"] for r in rows]))}
    for dname in ("nodrift", "drift"):
        induced = np.linalg.norm(finals[(dname, "heuristic")] - finals[(dname, "pause")], axis=1)
        out[f"{dname}|induced_shift_matched"] = float(np.mean(induced))
    drift_only = np.linalg.norm(finals[("drift", "pause")] - finals[("nodrift", "pause")], axis=1)
    out["drift_shift_pause_matched"] = float(np.mean(drift_only))
    return out


def part2():
    global driver_obj
    out = {}
    for sc_name, sc in (("B2_heterogeneous", SCENARIOS["B2_heterogeneous"]), ("B3_drift", SCENARIOS["B3_drift"])):
        for name, mk in (("passive_heuristic", "heuristic"), ("exploit", "exploit"), ("disagree", "disagree"), ("eig", "eig")):
            if name == "exploit": driver_obj = CausalController(1.23, 0.7, seed=0, belief_kind="tracking")
            elif name == "disagree": driver_obj = ActiveProbingPolicy(0.7, "tracking")
            elif name == "eig": driver_obj = EIGProbingPolicy(0.7, "tracking")
            rows = []
            for ep in range(10):
                if name == "exploit": driver_obj = CausalController(1.23, 0.7, seed=0, belief_kind="tracking")
                elif name == "disagree": driver_obj = ActiveProbingPolicy(0.7, "tracking")
                elif name == "eig": driver_obj = EIGProbingPolicy(0.7, "tracking")
                rows.append(run_episode(sc, mk if name == "passive_heuristic" else name, ep))
            out[f"{sc_name}|{name}"] = {
                "err_vs_intrinsic_pref0": float(np.mean([np.linalg.norm(r["est"] - r["pref0"]) for r in rows])),
                "err_vs_current_pref": float(np.mean([np.linalg.norm(r["est"] - r["pref_final"]) for r in rows])),
                "engagement": float(np.mean([r["engagement"] for r in rows])),
                "trust_loss": float(np.mean([r["trust_loss"] for r in rows])),
                "fatigue_final": float(np.mean([r["fatigue"] for r in rows])),
                "steps": float(np.mean([r["steps"] for r in rows]))}
    return out


def main():
    os.makedirs(ROOT, exist_ok=True)
    f = factorial(); print("FACTORIAL", json.dumps(f, indent=1), flush=True)
    p = part2(); print("PART2", json.dumps(p, indent=1), flush=True)
    json.dump({"factorial": f, "part2": p}, open(f"{ROOT}/summary.json", "w"), indent=2)
    print(f"-> {ROOT}/summary.json")


if __name__ == "__main__": main()
