"""Preference identifiability experiments. NEW seed namespace 7000 (independent
of all prior test seeds). Forced-exposure protocol: episodes run to the full
horizon ignoring the stochastic termination flag — this measures information
vs exposure, and the behavioural cost is reported alongside, per instructions.
Exp1 horizons 12/24/48/96 (checkpoints inside one 96-step run, paired).
Exp2 active probing vs passive heuristic vs exploitative tracking controller.
Exp3 per-topic recoverability + proper calibration (Dirichlet std for v2,
particle std otherwise).
"""
from __future__ import annotations
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from environment.environment import MosaicEnv
from environment.benchmark import SCENARIOS
from environment.algorithms import BASELINES
from environment.causal_controller import make_belief, CausalController
from environment.probing import ActiveProbingPolicy
from environment import simulation as sim

ROOT = "experiments/identifiability"
SEED = 7000
CHECKPOINTS = [6, 12, 24, 48, 96]


def _interval_std(belief, est):
    if hasattr(belief, "counts"):  # Dirichlet posterior std
        S = belief.counts.sum(); return np.sqrt(est * (1 - est) / (S + 1))
    prefs = np.stack([s.pref for _, s in belief.particles])
    return np.sqrt(np.average((prefs - est) ** 2, axis=0, weights=belief.weights))


def run_episodes(driver_fn, belief_kind, scenario, n_eps=10, horizon=96, seed_base=SEED):
    """driver_fn(obs, env, rng, belief) -> action; belief may be None for controllers."""
    trajs, topics = [], []
    for ep in range(n_eps):
        belief = make_belief(belief_kind, 12 if belief_kind != "baseline" else 6, seed=ep) if belief_kind else None
        env = MosaicEnv(SCENARIOS[scenario]); obs, info = env.reset(seed=seed_base + ep)
        rng = np.random.default_rng(seed_base + ep)
        traj = {"mae": {}, "eng": 0.0, "trust_loss": 0.0, "fatigue": 0.0, "clicks": 0}
        trust0 = env.state.trust; exposure = np.zeros(6)
        external_belief = belief is not None and not hasattr(driver_fn, "belief")
        for step in range(1, horizon + 1):
            a = driver_fn(obs, env, rng, belief)
            item = env.catalog[a] if a < 24 else None
            if item is not None: exposure[int(np.argmax(item.relevance))] += 1
            obs, r, t, tr, info = env.step(a)
            traj["eng"] += r; traj["clicks"] += int(obs[6] > 0.5)
            if external_belief and belief is not None and step < horizon:
                pass  # belief advanced inside driver wrappers below
            if belief is not None:
                est = belief.pref_estimate() if hasattr(belief, "pref_estimate") else np.average(
                    np.stack([s.pref for _, s in belief.particles]), axis=0, weights=belief.weights)
                if step in CHECKPOINTS:
                    traj["mae"][step] = float(np.linalg.norm(est - env.state.pref))
                    traj[f"cov_{step}"] = float(np.mean(np.abs(env.state.pref - est) <= 1.96 * _interval_std(belief, est) + 1e-9))
        traj["trust_loss"] = float(trust0 - env.state.trust); traj["fatigue"] = float(env.state.fatigue)
        true_pref = env.state.pref; est_final = traj.get("est_final")
        topics.append({"exposure": exposure.tolist(), "true_pref": true_pref.tolist(),
                       "mae_final": traj["mae"].get(96, traj["mae"].get(max(traj["mae"]) if traj["mae"] else 96, 0.0))})
        trajs.append(traj)
    return trajs, topics


def heuristic_driver(belief_kind):
    def drv(obs, env, rng, belief):
        a = BASELINES["heuristic"](obs, env, rng)
        # advance external belief AFTER action using next obs is handled by caller pattern:
        drv.pending = (a, env.catalog[a] if a < 24 else None)
        return a
    return drv


def tracked_episodes(scenario, belief_kind, n_eps=10, policy="heuristic"):
    """Unified loop: external belief advanced with the post-action obs each step."""
    trajs = []
    for ep in range(n_eps):
        belief = make_belief(belief_kind, 12 if belief_kind != "baseline" else 6, seed=ep)
        env = MosaicEnv(SCENARIOS[scenario]); obs, info = env.reset(seed=SEED + ep)
        rng = np.random.default_rng(SEED + ep); traj = {"mae": {}, "eng": 0.0, "clicks": 0}
        trust0 = env.state.trust; prev = None; exposure = np.zeros(6)
        active = ActiveProbingPolicy(0.7, belief_kind) if policy == "active" else None
        ctrl = CausalController(1.23, 0.7, seed=0, belief_kind=belief_kind) if policy == "exploit" else None
        for step in range(1, 97):
            if prev is not None and policy == "heuristic":
                belief.advance(prev[0], prev[1], env._history_topics, obs)
            if policy == "heuristic": a = BASELINES["heuristic"](obs, env, rng)
            elif policy == "active": a = active(obs, env, rng); belief = active.belief
            else: a = ctrl(obs, env, rng); belief = ctrl.belief
            item = env.catalog[a] if a < 24 else None
            if item is not None: exposure[int(np.argmax(item.relevance))] += 1
            obs, r, t, tr, info = env.step(a); traj["eng"] += r; traj["clicks"] += int(obs[6] > 0.5)
            prev = (a, item)
            est = belief.pref_estimate() if hasattr(belief, "pref_estimate") else np.average(
                np.stack([s.pref for _, s in belief.particles]), axis=0, weights=belief.weights)
            if step in CHECKPOINTS:
                traj["mae"][step] = float(np.linalg.norm(est - env.state.pref))
                traj[f"cov_{step}"] = float(np.mean(np.abs(env.state.pref - est) <= 1.96 * _interval_std(belief, est) + 1e-9))
        traj["trust_loss"] = float(trust0 - env.state.trust); traj["fatigue"] = float(env.state.fatigue)
        traj["exposure"] = exposure.tolist(); traj["true_pref"] = env.state.pref.tolist()
        traj["est_final_vec"] = est.tolist()
        trajs.append(traj)
    return trajs


def summarize_trajs(trajs):
    out = {}
    for h in CHECKPOINTS:
        vals = [t["mae"][h] for t in trajs if h in t["mae"]]
        covs = [t[f"cov_{h}"] for t in trajs if f"cov_{h}" in t]
        if vals: out[f"mae@{h}"] = float(np.mean(vals)); out[f"coverage@{h}"] = float(np.mean(covs))
    base = out.get("mae@6", 0)
    for h in (12, 24, 48, 96):
        if f"mae@{h}" in out: out[f"info_per_step_6_to_{h}"] = float((base - out[f"mae@{h}"]) / max(h - 6, 1))
    out.update({"engagement_total": float(np.mean([t["eng"] for t in trajs])),
                "trust_loss": float(np.mean([t["trust_loss"] for t in trajs])),
                "fatigue_final": float(np.mean([t["fatigue"] for t in trajs]))})
    return out


def main():
    os.makedirs(ROOT, exist_ok=True); results = {}
    print("=== Exp1: passive horizon scaling ===", flush=True)
    for kind in ("baseline", "tracking", "v2"):
        trajs = tracked_episodes("B2_heterogeneous", kind, policy="heuristic")
        results[f"exp1|{kind}"] = summarize_trajs(trajs)
        print(f"  {kind}: { {k: round(v,3) for k,v in results[f'exp1|{kind}'].items() if 'mae' in k or 'info' in k} }", flush=True)
    print("=== Exp2: active probing (24-step cost accounting from 96-step runs) ===", flush=True)
    for policy, kind in (("heuristic", "tracking"), ("exploit", "tracking"), ("active", "tracking")):
        trajs = tracked_episodes("B2_heterogeneous", kind, policy=policy)
        s = summarize_trajs(trajs); results[f"exp2|{policy}"] = s
        mae_gain = s.get("mae@6", 0) - s.get("mae@96", 0)
        print(f"  {policy}: mae@24={s.get('mae@24'):.3f} mae@96={s.get('mae@96'):.3f} eng={s['engagement_total']:.2f} "
              f"trust_loss={s['trust_loss']:.2f} fatigue={s['fatigue_final']:.2f}", flush=True)
    print("=== Exp3: per-topic identifiability (tracking, passive) ===", flush=True)
    trajs = tracked_episodes("B2_heterogeneous", "tracking", policy="heuristic")
    exp_all = np.stack([t["exposure"] for t in trajs]); true_all = np.stack([t["true_pref"] for t in trajs])
    est_all = np.stack([t["est_final_vec"] for t in trajs])
    per_topic_mae = np.abs(est_all - true_all).mean(0)
    dominant_acc = float(np.mean(np.argmax(est_all, 1) == np.argmax(true_all, 1)))
    exposure_flat, error_flat = exp_all.ravel(), np.abs(est_all - true_all).ravel()
    from scipy import stats
    rho, pv = stats.spearmanr(exposure_flat, error_flat)
    results["exp3"] = {"per_topic_mae": per_topic_mae.tolist(), "dominant_topic_accuracy": dominant_acc,
                       "exposure_error_spearman": float(rho), "exposure_error_p": float(pv),
                       " mean_exposure_per_topic": exp_all.mean(0).tolist()}
    print(f"  per-topic MAE={np.round(per_topic_mae,3)} dominant-acc={dominant_acc:.2f} rho(exposure,error)={rho:.2f} p={pv:.3f}", flush=True)
    json.dump(results, open(f"{ROOT}/summary.json", "w"), indent=2, default=float)
    print(f"-> {ROOT}/summary.json")


if __name__ == "__main__": main()
