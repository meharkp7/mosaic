import numpy as np
from environment.environment import MosaicEnv
from environment.benchmark import SCENARIOS, evaluate
from environment.algorithms import PPOTrainer

def test_recurrent_trains_and_evaluates():
    env_fn = lambda: MosaicEnv(SCENARIOS["B4_partial"])
    tr = PPOTrainer(env_fn, mode="ppo", seed=0, arch="recurrent"); tr.train(total_steps=1024, rollout=512)
    r = evaluate(lambda o, e, rng: tr.predict_recurrent(o, e), "B4_partial", n_episodes=2)
    assert r["n"] == 2
