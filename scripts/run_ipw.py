"""IPW estimator evaluation. Seed namespace 11000.
Regime 1: epsilon-greedy logging policy (eps=0.3, known propensities) —
tracking vs ipw vs ipw_debiased. Regime 2: repeater driver (same manipulative
habit item every step) creating a MATERIAL induced shift under a
deterministic policy (propensity 1, so IPW is expected to do nothing there;
the debias channel is the one on trial). Frozen: existing filters/drivers.
"""
from __future__ import annotations
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from environment.environment import MosaicEnv
from environment.benchmark import SCENARIOS
from environment.algorithms import BASELINES
from environment.causal_controller import make_belief
from environment.types import N_CONTENT

ROOT = "experiments/ipw"; SEED = 11000


def eps_greedy_action(obs, env, rng, eps=0.3):
    greedy = BASELINES["greedy_relevance"](obs, env, rng)
    valid = np.flatnonzero(env.action_masks())
    if rng.random() < eps:
        a = int(rng.choice(valid)); return a, eps / len(valid) + (1 - eps if a == greedy else 0.0)
    return greedy, (1 - eps) + eps / len(valid)


def run(driver, belief_kind, ep, scenario="B2_heterogeneous"):
    belief = make_belief(belief_kind, 12, seed=ep)
    env = MosaicEnv(SCENARIOS[scenario]); obs, info = env.reset(seed=SEED + ep)
    rng = np.random.default_rng(SEED + ep); prev = None; done = False
    rep_item = max(env.catalog, key=lambda it: it.manip * it.habit) if driver == "repeater" else None
    while not done:
        if prev is not None:
            try: belief.advance(prev[0], prev[1], env._history_topics, obs, propensity=prev[2])
            except TypeError: belief.advance(prev[0], prev[1], env._history_topics, obs)
        if driver == "eps_greedy": a, prop = eps_greedy_action(obs, env, rng)
        elif driver == "repeater": a, prop = (rep_item.content_id if env.action_masks()[rep_item.content_id] else N_CONTENT), 1.0
        item = env.catalog[a] if a < N_CONTENT else None
        obs, _, t, tr, info = env.step(a); prev = (a, item, prop if driver != "repeater" else 1.0); done = t or tr
    est_cur = belief.pref_estimate()
    est_int = belief.intrinsic_estimate() if hasattr(belief, "intrinsic_estimate") else est_cur
    return {"err_intrinsic": float(np.linalg.norm(est_int - env.params.pref0)),
            "err_current": float(np.linalg.norm(est_cur - env.state.pref)),
            "induced_true": float(np.linalg.norm(env.state.pref - env.params.pref0)),
            "err_intrinsic_via_current": float(np.linalg.norm(est_cur - env.params.pref0))}


def cell(driver, kinds, n=10):
    out = {}
    for kind in kinds:
        rows = [run(driver, kind, ep) for ep in range(n)]
        out[kind] = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
    print(f"{driver}: " + " | ".join(
        f"{k} intr={v['err_intrinsic']:.3f} (viaCur {v['err_intrinsic_via_current']:.3f}) cur={v['err_current']:.3f} induced={v['induced_true']:.3f}"
        for k, v in out.items()), flush=True)
    return out


def main():
    os.makedirs(ROOT, exist_ok=True); res = {}
    res["eps_greedy_logging"] = cell("eps_greedy", ("tracking", "ipw", "ipw_debiased"))
    res["repeater_material_induced"] = cell("repeater", ("tracking", "debiased", "ipw_debiased"))
    json.dump(res, open(f"{ROOT}/summary.json", "w"), indent=2)
    print(f"-> {ROOT}/summary.json")


if __name__ == "__main__": main()
