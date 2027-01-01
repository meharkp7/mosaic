"""Train PPO on KuaiRand replay (train-split users only), evaluate frozen
on test-split users with temporal cutoff. Usage: run_kuairand_ppo.py [steps] [n_eval]"""
import json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from environment.kuairand import KuaiRandData, DEFAULT_ROOT
from environment.kuairand_env import KuaiRandEnv, evaluate_replay
from environment.benchmark import SCENARIOS
from environment.algorithms import PPOTrainer, BASELINES

def main(steps=12000, n_eval=15):
    data = KuaiRandData(os.environ.get("KUAIRAND_ROOT", DEFAULT_ROOT))
    cfg = SCENARIOS["B2_heterogeneous"]
    train_pool = data.split_user_ids("train")
    env_fn = lambda: KuaiRandEnv(cfg, data, user_pool=train_pool)
    tr = PPOTrainer(env_fn, mode="ppo", seed=0)
    t0 = time.time(); tr.train(total_steps=steps, rollout=512)
    print(f"trained {steps} steps in {time.time()-t0:.0f}s diag={tr.diagnostics[-1] if tr.diagnostics else None}")
    os.makedirs("experiments/kuairand", exist_ok=True)
    tr.save("experiments/kuairand/ppo_replay.pt")
    out = {}
    for name, fn in [("heuristic", BASELINES["heuristic"]), ("greedy_relevance", BASELINES["greedy_relevance"])]:
        out[name] = evaluate_replay(fn, data, n_episodes=n_eval, split="test", replay_after=20220501, min_replayable=12)
    out["ppo_replay"] = evaluate_replay(lambda o, e, r: tr.predict(o, e.action_masks()), data,
                                        n_episodes=n_eval, split="test", replay_after=20220501, min_replayable=12)
    for k, v in out.items():
        print(f"{k:18s} eng={v['genuine_engagement_mean']:.3f} trust={v['trust_final_mean']:.3f} replay_frac={v['replay_frac_of_recommends']:.2f}")
    clean = {k: {kk: vv for kk, vv in v.items() if not kk.startswith("_")} for k, v in out.items()}
    json.dump({"steps": steps, "results": clean}, open("experiments/kuairand/ppo_results.json", "w"), indent=2, default=float)
    print("wrote experiments/kuairand/ppo_results.json + ppo_replay.pt")

if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 12000, int(sys.argv[2]) if len(sys.argv) > 2 else 15)
