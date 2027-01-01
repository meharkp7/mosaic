"""Actual-data MOSAIC visualisations: feedback trajectories (trust/fatigue),
counterfactual amplification per step, on one matched user (seed 3000, B2)."""
from __future__ import annotations
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from environment.environment import MosaicEnv
from environment.benchmark import SCENARIOS
from environment.algorithms import BASELINES
from environment.amplification import MosaicShieldPolicy


def run_traj(policy_fn, record=False):
    env = MosaicEnv(SCENARIOS["B2_heterogeneous"]); obs, info = env.reset(seed=3000)
    rng = np.random.default_rng(3000); trust, fat, gains, shields = [], [], [], []
    done = False
    while not done:
        a = policy_fn(obs, env, rng)
        if record:
            gains.append(policy_fn.last_decision["gain_risk"]); shields.append(int(policy_fn.last_decision["shielded"]))
        obs, _, t, tr, info = env.step(a)
        trust.append(env.state.trust); fat.append(env.state.fatigue); done = t or tr
    return trust, fat, gains, shields


def main():
    os.makedirs("experiments/mosaic_amplification", exist_ok=True)
    mosaic = MosaicShieldPolicy(0.18)
    t_h, f_h, _, _ = run_traj(BASELINES["heuristic"])
    t_b, f_b, gains, shields = run_traj(mosaic, record=True)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    axes[0].plot(t_h, label="heuristic"); axes[0].plot(t_b, label="MOSAIC 0.18"); axes[0].set_title("Trust trajectory (matched user)"); axes[0].legend()
    axes[1].plot(f_h, label="heuristic"); axes[1].plot(f_b, label="MOSAIC 0.18"); axes[1].set_title("Fatigue trajectory"); axes[1].legend()
    axes[2].bar(range(len(gains)), gains); axes[2].axhline(0.18, color="r", label="envelope")
    for i, s in enumerate(shields):
        if s: axes[2].plot(i, gains[i], "ro")
    axes[2].set_title("MOSAIC chosen-action gain (red dot = shielded)"); axes[2].legend()
    for ax in axes: ax.set_xlabel("step")
    fig.tight_layout(); fig.savefig("experiments/mosaic_amplification/trajectories.png", dpi=130)
    print("saved experiments/mosaic_amplification/trajectories.png", len(t_b), "mosaic steps,", sum(shields), "shielded")


if __name__ == "__main__": main()
