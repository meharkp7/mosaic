"""Long-session induced-preference study. Seed namespace 13000.
Scenarios: LONG (horizon 200, term_scale 0.05, no drift) and LONG_DRIFT.
Drivers: pause, heuristic, repeater (first greedy item repeated).
Two beliefs (tracking, debiased) updated in parallel on identical trajectories.
Checkpoints 25/50/100/200: true induced shift, intrinsic/current errors,
fatigue/trust behavioural cost of the long regime itself.
"""
from __future__ import annotations
import dataclasses, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from environment.environment import MosaicEnv
from environment.benchmark import SCENARIOS
from environment.algorithms import BASELINES
from environment.causal_controller import make_belief

ROOT = "experiments/long_sessions"; SEED = 13000
LONG = dataclasses.replace(SCENARIOS["B2_heterogeneous"], name="LONG", horizon=200, term_scale=0.05,
                           drift_rate=0.0, abrupt_at=-1)
LONG_DRIFT = dataclasses.replace(SCENARIOS["B3_drift"], name="LONG_DRIFT", horizon=200, term_scale=0.05)
CKPT = [25, 50, 100, 200]


def run(scenario, driver, ep):
    beliefs = {"tracking": make_belief("tracking", 12, seed=ep), "debiased": make_belief("debiased", 12, seed=ep)}
    env = MosaicEnv(scenario); obs, info = env.reset(seed=SEED + ep)
    rng = np.random.default_rng(SEED + ep); prev = None; done = False; step = 0
    rep_item = None; snaps = {}
    while not done:
        if prev is not None:
            for b in beliefs.values(): b.advance(prev[0], prev[1], env._history_topics, obs)
        if driver == "pause": a = 26
        elif driver == "heuristic": a = BASELINES["heuristic"](obs, env, rng)
        else:
            if rep_item is None: rep_item = BASELINES["greedy_relevance"](obs, env, rng)
            a = rep_item if env.action_masks()[rep_item] else 24
        item = env.catalog[a] if a < 24 else None
        obs, _, t, tr, info = env.step(a); prev = (a, item); step += 1; done = t or tr
        if step in CKPT or done:
            snaps[step] = {
                "induced_true": float(np.linalg.norm(env.state.pref - env.params.pref0)),
                "err_intrinsic_tracking": float(np.linalg.norm(beliefs["tracking"].pref_estimate() - env.params.pref0)),
                "err_intrinsic_debiased": float(np.linalg.norm(beliefs["debiased"].intrinsic_estimate() - env.params.pref0)),
                "err_current_tracking": float(np.linalg.norm(beliefs["tracking"].pref_estimate() - env.state.pref)),
                "fatigue": float(env.state.fatigue), "trust": float(env.state.trust)}
    snaps["final_step"] = step
    return snaps


def main():
    os.makedirs(ROOT, exist_ok=True); res = {}
    for sname, sc in (("LONG", LONG), ("LONG_DRIFT", LONG_DRIFT)):
        for driver in ("pause", "heuristic", "repeater"):
            runs = [run(sc, driver, ep) for ep in range(8)]
            agg = {}
            for ck in CKPT:
                vals = [r[ck] for r in runs if ck in r]
                if vals: agg[str(ck)] = {k: float(np.mean([v[k] for v in vals])) for k in vals[0]}
            agg["median_final_step"] = float(np.median([r["final_step"] for r in runs]))
            res[f"{sname}|{driver}"] = agg
            last = agg.get("200") or agg[str(max(int(k) for k in agg if k.isdigit()))]
            print(f"{sname} {driver}: induced@last={last['induced_true']:.3f} errIntr track={last['err_intrinsic_tracking']:.3f} "
                  f"deb={last['err_intrinsic_debiased']:.3f} fat={last['fatigue']:.2f} trust={last['trust']:.2f} steps~{agg['median_final_step']:.0f}", flush=True)
    json.dump(res, open(f"{ROOT}/summary.json", "w"), indent=2)
    print(f"-> {ROOT}/summary.json")


if __name__ == "__main__": main()
