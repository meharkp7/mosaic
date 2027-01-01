"""Final-stage evaluations: (1) model-consistent belief intrinsic recovery,
(2) drift-detection delay in the long regime, (3) paced episodic budget
confirmatory test (frozen budgets, test seeds — first_step was validated
earlier and frozen before this run)."""
from __future__ import annotations
import dataclasses, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from environment.environment import MosaicEnv
from environment.benchmark import SCENARIOS
from environment.algorithms import BASELINES
from environment.causal_controller import make_belief
from environment.unified_controller import UnifiedController

ROOT = "experiments/final_stage"
NODRIFT = dataclasses.replace(SCENARIOS["B2_heterogeneous"], name="B2_nodrift", drift_rate=0.0, abrupt_at=-1)
LONG = dataclasses.replace(SCENARIOS["B2_heterogeneous"], name="LONG", horizon=200, term_scale=0.05, drift_rate=0.0, abrupt_at=-1)
LONG_DRIFT = dataclasses.replace(SCENARIOS["B3_drift"], name="LONG_DRIFT", horizon=200, term_scale=0.05)


def belief_episode(scenario, ep, kinds, horizon=None, seed_base=9000, track_mae=False):
    beliefs = {k: make_belief(k, 12, seed=ep) for k in kinds}
    env = MosaicEnv(scenario); obs, info = env.reset(seed=seed_base + ep)
    rng = np.random.default_rng(seed_base + ep); prev = None; done = False; step = 0; mae_traj = []
    while not done:
        if prev is not None:
            for b in beliefs.values(): b.advance(prev[0], prev[1], env._history_topics, obs)
        a = BASELINES["heuristic"](obs, env, rng); item = env.catalog[a] if a < 24 else None
        obs, _, t, tr, info = env.step(a); prev = (a, item); step += 1
        if track_mae:
            mae_traj.append({k: float(np.linalg.norm(
                (b.intrinsic_estimate() if hasattr(b, "intrinsic_estimate") else b.pref_estimate()) - env.params.pref0)) for k, b in beliefs.items()} |
                {"step": step, "mae_current_tracking": float(np.linalg.norm(beliefs["tracking"].pref_estimate() - env.state.pref))})
        done = (step >= horizon) if horizon else (t or tr)
    out = {}
    for k, b in beliefs.items():
        est_i = b.intrinsic_estimate() if hasattr(b, "intrinsic_estimate") else b.pref_estimate()
        out[k] = {"err_intrinsic": float(np.linalg.norm(est_i - env.params.pref0)),
                  "err_current": float(np.linalg.norm(b.pref_estimate() - env.state.pref))}
    out["_induced"] = float(np.linalg.norm(env.state.pref - env.params.pref0))
    out["_traj"] = mae_traj
    return out


def main():
    os.makedirs(ROOT, exist_ok=True); res = {}
    kinds = ("tracking", "debiased", "model_consistent")
    for label, sc, hor, sb in (("natural_nodrift", NODRIFT, None, 9000), ("long_heuristic", LONG, 200, 13000)):
        rows = [belief_episode(sc, ep, kinds, hor, sb) for ep in range(8)]
        res[label] = {k: {"err_intrinsic": float(np.mean([r[k]["err_intrinsic"] for r in rows])),
                          "err_current": float(np.mean([r[k]["err_current"] for r in rows]))} for k in kinds}
        res[label]["true_induced"] = float(np.mean([r["_induced"] for r in rows]))
        print(label, {k: round(v["err_intrinsic"], 3) for k, v in res[label].items() if isinstance(v, dict)}, "induced", round(res[label]["true_induced"], 3), flush=True)
    # drift delay: LONG_DRIFT abrupt at 25; delay = steps after 25 for intrinsic MAE to return within 0.05 of its step-24 value
    delays = {k: [] for k in kinds}
    for ep in range(8):
        r = belief_episode(LONG_DRIFT, ep, kinds, 200, 13000, track_mae=True); traj = r["_traj"]
        for k in kinds:
            base = next((x[k] for x in traj if x["step"] == 24), traj[0][k])
            hit = next((x["step"] - 25 for x in traj if x["step"] > 25 and x[k] <= base + 0.05), None)
            delays[k].append(hit if hit is not None else 175)
    res["drift_delay_steps"] = {k: float(np.mean(v)) for k, v in delays.items()}
    print("drift delay:", res["drift_delay_steps"], flush=True)
    # paced confirmatory (test seeds 3000)
    budgets = json.load(open("experiments/unified/calibration.json"))["budgets_frozen_from_validation_seeds_2000"]
    from scripts.run_unified import eval_policy
    paced = {}
    for sc in ("B2_heterogeneous", "B4_partial"):
        paced[sc] = {}
        for name, mk in (("unified_horizon", lambda: UnifiedController(budgets, belief_kind="tracking", seed=0)),
                         ("unified_paced_firststep", lambda: UnifiedController(budgets, belief_kind="tracking", seed=0, episodic_check="first_step"))):
            out, _ = eval_policy(mk, sc, 20, seed_base=3000); paced[sc][name] = out
            print(f"paced {sc} {name}: eng={out['genuine_engagement_mean']:.3f} trust={out['trust_final_mean']:.3f} fatF={out['fatigue_final']:.3f} fb={out.get('fallback_rate',0):.2f}", flush=True)
    res["paced_confirmatory"] = paced
    json.dump(res, open(f"{ROOT}/summary.json", "w"), indent=2, default=float)
    print(f"-> {ROOT}/summary.json")


if __name__ == "__main__": main()
