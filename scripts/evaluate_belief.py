"""Clean belief-quality evaluation. One belief instance per episode (reset
with the episode — the earlier diagnostic reset envs mid-episode and mixed
beliefs across users). Ground truth read ONLY for offline scoring here.
Driver policy: heuristic (fixed, so filter differences are isolated).
Metrics: pref MAE trajectory, latent (fatigue/trust) MAE, click predictive
log-likelihood, pref interval coverage, ESS, drift-recovery delay (B3).
"""
from __future__ import annotations
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from environment.environment import MosaicEnv
from environment.benchmark import SCENARIOS
from environment.algorithms import BASELINES
from environment.causal_controller import BeliefState, TrackingBelief, make_belief
from environment import simulation as sim

ROOT = "experiments/belief_cycle"


def run_filter(kind, scenario, n_eps=10):
    rows = {"pref_mae_final": [], "pref_mae_mid": [], "fatigue_mae": [], "trust_mae": [],
            "loglik": [], "coverage": [], "ess": [], "drift_delay": []}
    for ep in range(n_eps):
        belief = make_belief(kind, 12 if kind != "baseline" else 6, seed=ep)
        env = MosaicEnv(SCENARIOS[scenario]); obs, info = env.reset(seed=3000 + ep)
        rng = np.random.default_rng(3000 + ep); done = False; step = 0
        pref_err_traj = []
        while not done:
            a = BASELINES["heuristic"](obs, env, rng)
            item = env.catalog[a] if a < 24 else None
            if item is not None:  # belief's click prediction BEFORE seeing outcome
                ps = []
                for p, s in belief.particles:
                    _, g = sim.response_probs(p, s, item, 0.0); ps.append(float(np.clip(0.15 + 0.7 * g, 0.02, 0.98)))
                pc = float(np.average(ps, weights=belief.weights))
            obs, _, t, tr, info = env.step(a); step += 1
            if item is not None:
                rows["loglik"].append(float(np.log(pc if obs[6] > 0.5 else 1 - pc)))
            belief.advance(a, item, env._history_topics, obs)
            w = belief.weights
            est = belief.pref_estimate() if hasattr(belief, 'pref_estimate') else np.average(np.stack([s.pref for _, s in belief.particles]), axis=0, weights=w)
            std = np.sqrt(np.average((np.stack([s.pref for _, s in belief.particles]) - est) ** 2, axis=0, weights=w))
            pref_err_traj.append(float(np.linalg.norm(est - env.state.pref)))
            rows["coverage"].append(float(np.mean(np.abs(env.state.pref - est) <= 1.96 * std + 1e-6)))
            rows["fatigue_mae"].append(float(abs(np.average([s.fatigue for _, s in belief.particles], weights=w) - env.state.fatigue)))
            rows["trust_mae"].append(float(abs(np.average([s.trust for _, s in belief.particles], weights=w) - env.state.trust)))
            rows["ess"].append(float(1 / np.sum(w ** 2)))
            done = t or tr
        rows["pref_mae_final"].append(pref_err_traj[-1]); rows["pref_mae_mid"].append(pref_err_traj[len(pref_err_traj) // 2])
        if scenario == "B3_drift" and len(pref_err_traj) > 30:  # abrupt shift at step 25 in env dynamics is scenario-level; delay proxy: steps from ep start for error to halve
            half = next((i for i, e in enumerate(pref_err_traj) if e < 0.5 * pref_err_traj[0]), len(pref_err_traj))
            rows["drift_delay"].append(half)
    return {k: float(np.mean(v)) if v else None for k, v in rows.items()}


def main(kinds=("baseline", "tracking")):
    os.makedirs(ROOT, exist_ok=True); out = {}
    for sc in ("B2_heterogeneous", "B3_drift", "B4_partial"):
        for kind in kinds:
            out[f"{sc}|{kind}"] = run_filter(kind, sc)
            print(f"{sc} {kind}: { {k: (round(v,3) if v is not None else None) for k,v in out[f'{sc}|{kind}'].items()} }", flush=True)
    json.dump(out, open(f"{ROOT}/belief_quality_clean.json", "w"), indent=2)
    print(f"-> {ROOT}/belief_quality_clean.json")


if __name__ == "__main__":
    main(tuple(sys.argv[1].split(",")) if len(sys.argv) > 1 else ("baseline", "tracking"))
