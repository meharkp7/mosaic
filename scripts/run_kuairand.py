"""Run policies on the KuaiRand replay env and compare with the synthetic
env on the same scenario. Usage: python scripts/run_kuairand.py [n_episodes]
Artefacts: experiments/kuairand/results.json (no raw data copied)."""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from environment.kuairand import KuaiRandData, DEFAULT_ROOT
from environment.kuairand_env import evaluate_replay
from environment.benchmark import evaluate, SCENARIOS
from environment.algorithms import BASELINES


def clean(r):
    return {k: v for k, v in r.items() if not k.startswith("_")}


def main(n_episodes=20):
    root = os.environ.get("KUAIRAND_ROOT", DEFAULT_ROOT)
    data = KuaiRandData(root)
    print(f"random log: {len(data.logs)} rows, {data.logs.user_id.nunique()} users, "
          f"{data.logs.video_id.nunique()} videos, tags for {len(data.tags)} videos")
    print(f"empirical click rate (random exposure): {data.global_click_rate:.3f} "
          f"| match {data.match_click_rate(True):.3f} vs miss {data.match_click_rate(False):.3f}")
    out = {"dataset": {"rows": int(len(data.logs)), "users": int(data.logs.user_id.nunique()),
                       "videos": int(data.logs.video_id.nunique()),
                       "click_rate_random": data.global_click_rate}, "replay": {}, "synthetic": {}}
    for name, fn in BASELINES.items():
        r = evaluate_replay(fn, data, "B2_heterogeneous", n_episodes=n_episodes,
                            split="test", replay_after=20220501, min_replayable=12)
        out["replay"][name] = clean(r)
        print(f"[replay]    {name:18s} eng={r['genuine_engagement_mean']:.3f} trust={r['trust_final_mean']:.3f} "
              f"replay_frac={r['replay_frac_of_recommends']:.2f} sources={r['source_counts']} "
              f"eligible={r['eligible_users']}/{r['pool_users_total']}")
        s = evaluate(fn, "B2_heterogeneous", n_episodes=n_episodes)
        out["synthetic"][name] = clean(s)
        print(f"[synthetic] {name:18s} eng={s['genuine_engagement_mean']:.3f} trust={s['trust_final_mean']:.3f}")
    os.makedirs("experiments/kuairand", exist_ok=True)
    with open("experiments/kuairand/results.json", "w") as f:
        json.dump(out, f, indent=2, default=float)
    print("wrote experiments/kuairand/results.json")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 20)
