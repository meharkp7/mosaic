"""Point 2 experiments: adaptive collapse/selection, recurrent vs scorer,
unified+model_consistent, pacing fatigue, long-horizon belief calibration."""
import json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from dataclasses import replace
from environment.environment import MosaicEnv
from environment.benchmark import SCENARIOS, evaluate
from environment.algorithms import PPOTrainer, BASELINES
from environment.checkpointing import train_with_selection
from environment.unified_controller import UnifiedController
from environment.pacing import PacingPolicy
from environment.causal_controller import make_belief
from scripts.run_unified import eval_policy

ROOT = "experiments/point2"; os.makedirs(ROOT, exist_ok=True)
out = {}

def p2a():
    res = {}
    for mode in ("adaptive", "ppo"):
        factory = lambda m=mode: PPOTrainer(lambda: MosaicEnv(SCENARIOS["B2_heterogeneous"]), mode=m, seed=0)
        tr, rep = train_with_selection(factory, "B2_heterogeneous", total_steps=12288, interval=4096,
                                       out_dir=f"{ROOT}/selection_{mode}", n_val=12, rollout=512)
        res[mode] = rep
        print(f"[P2a {mode}] final eng={rep['final']['engagement']:.3f} collapsed={rep['final']['collapsed']} "
              f"selected step={rep['selection']['selected_step']} eng={rep['best_validation']['engagement']:.3f} collapsed={rep['best_validation']['collapsed']}")
    return res

def p2b():
    res = {}
    for arch in ("scorer", "recurrent"):
        tr = PPOTrainer(lambda: MosaicEnv(SCENARIOS["B4_partial"]), mode="ppo", seed=0, arch=arch)
        tr.train(total_steps=8192, rollout=512)
        if arch == "recurrent":
            r = evaluate(lambda o, e, rng, t=tr: t.predict_recurrent(o, e), "B4_partial", n_episodes=12)
        else:
            r = evaluate(lambda o, e, rng, t=tr: t.predict(o, e.action_masks()), "B4_partial", n_episodes=12)
        res[arch] = {"eng": r["genuine_engagement_mean"], "trust": r["trust_final_mean"]}
        print(f"[P2b {arch}] eng={r['genuine_engagement_mean']:.3f} trust={r['trust_final_mean']:.3f}")
    h = evaluate(BASELINES["heuristic"], "B4_partial", n_episodes=12)
    res["heuristic"] = {"eng": h["genuine_engagement_mean"], "trust": h["trust_final_mean"]}
    return res

def p2c():
    res = {}
    budgets = {d: 1e18 for d in ("fatigue", "trust", "habit", "satisfaction")}
    for sc in ("B2_heterogeneous", "B3_drift"):
        res[sc] = {}
        for kind in ("tracking", "model_consistent"):
            r, _ = eval_policy(lambda k=kind: UnifiedController(budgets, belief_kind=k, episodic=False, seed=0), sc, n=10)
            res[sc][kind] = {"eng": r["genuine_engagement_mean"], "trust": r["trust_final_mean"], "fatigue": r["fatigue_final"]}
            print(f"[P2c {sc} {kind}] eng={r['genuine_engagement_mean']:.3f} trust={r['trust_final_mean']:.3f} fat={r['fatigue_final']:.3f}")
    return res

def p2d():
    res = {}
    for name, mk in (("heuristic", lambda: BASELINES["heuristic"]),
                     ("pacing6", lambda: PacingPolicy(pause_every=6)),
                     ("pacing4", lambda: PacingPolicy(pause_every=4))):
        pol = mk()
        r, _ = eval_policy(lambda p=pol: p, "B2_heterogeneous", n=12)
        res[name] = {"eng": r["genuine_engagement_mean"], "trust": r["trust_final_mean"], "fatigue": r["fatigue_final"]}
        print(f"[P2d {name}] eng={r['genuine_engagement_mean']:.3f} trust={r['trust_final_mean']:.3f} fat={r['fatigue_final']:.3f}")
    return res

def p2e():
    cfg = replace(SCENARIOS["B3_drift"], horizon=120)
    res = {}
    for kind in ("baseline", "tracking", "model_consistent"):
        errs, covs = [], []
        for ep in range(6):
            belief = make_belief(kind, 12, seed=ep); env = MosaicEnv(cfg)
            obs, info = env.reset(seed=3000 + ep); rng = np.random.default_rng(3000 + ep); done = False
            while not done:
                a = BASELINES["heuristic"](obs, env, rng); item = env.catalog[a] if a < 24 else None
                obs, _, t, tr, info = env.step(a); belief.advance(a, item, env._history_topics, obs)
                est = belief.pref_estimate() if hasattr(belief, "pref_estimate") else np.average(np.stack([s.pref for _, s in belief.particles]), axis=0, weights=belief.weights)
                std = np.sqrt(np.average((np.stack([s.pref for _, s in belief.particles]) - est) ** 2, axis=0, weights=belief.weights))
                errs.append(float(np.linalg.norm(est - env.state.pref)))
                covs.append(float(np.mean(np.abs(env.state.pref - est) <= 1.96 * std + 1e-6)))
                done = t or tr
        res[kind] = {"pref_err_last30": float(np.mean(errs[-30:])), "coverage_last30": float(np.mean(covs[-30:]))}
        print(f"[P2e {kind}] pref_err={res[kind]['pref_err_last30']:.3f} coverage={res[kind]['coverage_last30']:.3f} (horizon=120)")
    return res

if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    fns = {"p2a": p2a, "p2b": p2b, "p2c": p2c, "p2d": p2d, "p2e": p2e}
    for k, fn in fns.items():
        if which in ("all", k):
            t0 = time.time(); out[k] = fn(); print(f"{k} {time.time()-t0:.0f}s")
    prev = json.load(open(f"{ROOT}/summary.json")) if os.path.exists(f"{ROOT}/summary.json") else {}
    prev.update(out); json.dump(prev, open(f"{ROOT}/summary.json", "w"), indent=2, default=float)
    print(f"wrote {ROOT}/summary.json")
