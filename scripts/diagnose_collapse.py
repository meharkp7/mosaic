"""Phase 1 diagnostic: chunked training with external probes (algorithm untouched).
Per chunk, on a FIXED validation observation set + validation episodes, records:
policy entropy, action frequencies, approx KL vs previous chunk, V_E explained
variance, episode length, reward density. Also reward density under random policy.
Usage: python scripts/diagnose_collapse.py --seeds 0,1 --chunks 10 --chunk-steps 2048 --mode ppo
"""
from __future__ import annotations
import argparse, json, sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, torch
from environment.environment import MosaicEnv
from environment.benchmark import SCENARIOS
from environment.algorithms import PPOTrainer
from environment.types import N_CONTENT


def fixed_val_obs(scenario, n=256):
    env = MosaicEnv(SCENARIOS[scenario]); rng = np.random.default_rng(999)
    obs_list, masks = [], []
    obs, info = env.reset(seed=2000)
    while len(obs_list) < n:
        obs_list.append(obs); masks.append(info["mask"])
        obs, _, t, tr, info = env.step(int(rng.choice(np.flatnonzero(info["mask"]))))
        if t or tr: obs, info = env.reset(seed=2000 + len(obs_list))
    return np.array(obs_list), np.array(masks)


@torch.no_grad()
def probe(trainer, vobs, vmasks, prev_logits=None):
    logits, ve, _ = trainer.net(torch.as_tensor(vobs, dtype=torch.float32))
    lg = logits.clone(); lg[~torch.as_tensor(vmasks)] = -1e9
    dist = torch.distributions.Categorical(logits=lg)
    ent = float(dist.entropy().mean())
    am = torch.argmax(lg, 1).numpy()
    freq = {"recommend_frac": float((am < N_CONTENT).mean()), "diversify": float((am == N_CONTENT).mean()),
            "explore": float((am == N_CONTENT + 1).mean()), "pause": float((am == N_CONTENT + 2).mean())}
    kl = None
    if prev_logits is not None:
        p = torch.distributions.Categorical(logits=prev_logits); q = dist
        kl = float(torch.distributions.kl_divergence(p, q).mean())
    return ent, freq, kl, lg


def val_rollout(trainer, scenario, eps=10):
    env = MosaicEnv(SCENARIOS[scenario]); engs, lens, rews = [], [], []
    for i in range(eps):
        obs, info = env.reset(seed=2000 + i); tot, steps, done = 0.0, 0, False
        while not done:
            obs, r, t, tr, info = env.step(trainer.predict(obs, info["mask"]))
            tot += r; rews.append(r); steps += 1; done = t or tr
        engs.append(tot); lens.append(steps)
    return float(np.mean(engs)), float(np.mean(lens)), rews


def reward_density_random(scenario, eps=10):
    env = MosaicEnv(SCENARIOS[scenario]); rng = np.random.default_rng(0); rews = []
    for i in range(eps):
        obs, info = env.reset(seed=2000 + i); done = False
        while not done:
            obs, r, t, tr, info = env.step(int(rng.choice(np.flatnonzero(info["mask"]))))
            rews.append(r); done = t or tr
    a = np.array(rews)
    return {"frac_positive": float((a > 0).mean()), "frac_gt_0.1": float((a > 0.1).mean()),
            "mean": float(a.mean()), "p50": float(np.quantile(a, .5)), "p90": float(np.quantile(a, .9)), "max": float(a.max())}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--seeds", default="0,1"); ap.add_argument("--mode", default="ppo")
    ap.add_argument("--scenario", default="B2_heterogeneous"); ap.add_argument("--chunks", type=int, default=10)
    ap.add_argument("--chunk-steps", type=int, default=2048); a = ap.parse_args()
    print("reward density (random policy):", json.dumps(reward_density_random(a.scenario), indent=1))
    vobs, vmasks = fixed_val_obs(a.scenario)
    out = {}
    for seed in [int(s) for s in a.seeds.split(",")]:
        tr = PPOTrainer(lambda: MosaicEnv(SCENARIOS[a.scenario]), mode=a.mode, seed=seed)
        prev, rows = None, []
        for c in range(a.chunks):
            tr.train(total_steps=a.chunk_steps, rollout=1024)
            ent, freq, kl, lg = probe(tr, vobs, vmasks, prev); prev = lg
            eng, elen, _ = val_rollout(tr, a.scenario)
            row = {"chunk": c + 1, "steps": (c + 1) * a.chunk_steps, "entropy": round(ent, 4),
                   "kl_vs_prev": None if kl is None else round(kl, 5), "val_engagement": round(eng, 3),
                   "val_ep_len": round(elen, 1), **{k: round(v, 3) for k, v in freq.items()}}
            rows.append(row); print(f"seed={seed} {row}", flush=True)
        out[seed] = rows
    path = f"experiments/diagnosis_{a.mode}_B2.json"; os.makedirs("experiments", exist_ok=True)
    json.dump(out, open(path, "w"), indent=2); print("saved", path)


if __name__ == "__main__": main()
