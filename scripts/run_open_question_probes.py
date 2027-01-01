"""Open-question probes (remaining-work items 5 + 6):
  item 6: UnifiedController with belief_kind='model_consistent' (the
          belief-cycle winner) vs the default 'tracking' belief, inside
          the unified controller where it had never been evaluated.
  item 5: session pacing / recovery scheduling (PacingPolicy) vs plain
          heuristic across persistent cross-session users — the mechanism
          left untested after the paced episodic budget came back negative.

Usage: python scripts/run_open_question_probes.py
Artefact: experiments/open_questions/probe.json
"""
import json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from environment.environment import MosaicEnv
from environment.benchmark import SCENARIOS, summarize
from environment.algorithms import BASELINES
from environment.unified_controller import UnifiedController, DIMS
from environment.cross_session import run_cross_session
from environment.pacing import PacingPolicy

INF = {d: 1e18 for d in DIMS}


def eval_controller(make, scenario, n=20, seed_base=3000):
    cfg = SCENARIOS[scenario]; pol = make(); rows = []
    for i in range(n):
        env = MosaicEnv(cfg); obs, info = env.reset(seed=seed_base + i)
        rng = np.random.default_rng(seed_base + i)
        tot_r, tot_c, done = np.zeros(5), np.zeros(4), False
        while not done:
            obs, r, t, tr, info = env.step(pol(obs, env, rng))
            tot_r += info["reward_vector"]; tot_c += info["cost_vector"]; done = t or tr
        rows.append({"reward": tot_r, "cost": tot_c, "trust_final": env.state.trust,
                     "trust_min": env.state.trust, "vuln": env.params.vulnerability})
    s = summarize(rows)
    return {k: v for k, v in s.items() if not k.startswith("_")}


def main():
    out = {}
    t0 = time.time()
    unified = {}
    for sc in ("B2_heterogeneous", "B4_partial"):
        unified[sc] = {}
        for kind in ("tracking", "model_consistent"):
            r = eval_controller(lambda k=kind: UnifiedController(budgets=dict(INF), belief_kind=k, seed=0), sc)
            unified[sc][kind] = {"engagement": r["genuine_engagement_mean"],
                                 "trust": r["trust_final_mean"],
                                 "worst_group": r["worst_group_engagement"]}
            print(f"unified {sc} belief={kind}: eng={r['genuine_engagement_mean']:.3f} "
                  f"trust={r['trust_final_mean']:.3f}", flush=True)
    out["unified_belief"] = unified

    pacing = {}
    for name, fn in (("heuristic", BASELINES["heuristic"]),
                     ("pacing", PacingPolicy(base="heuristic", pause_every=6))):
        r = run_cross_session(fn, n_users=10, n_sessions=3, gap_hours=12.0)
        pacing[name] = r
        p = r["persistent"]
        print(f"cross-session {name}: persistent eng_last={p['eng_last']:.3f} "
              f"trust_last={p['trust_last']:.3f} fatigue_last={p['fatigue_last']:.3f} "
              f"trend={['%.2f' % x for x in p['eng_trend']]}", flush=True)
    out["cross_session_pacing"] = pacing
    out["secs"] = round(time.time() - t0, 1)
    os.makedirs("experiments/open_questions", exist_ok=True)
    json.dump(out, open("experiments/open_questions/probe.json", "w"), indent=2, default=float)
    print("wrote experiments/open_questions/probe.json")
    return out


if __name__ == "__main__":
    main()
