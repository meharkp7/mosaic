import numpy as np
from environment.environment import MosaicEnv
from environment.benchmark import SCENARIOS
from environment.algorithms import PPOTrainer

def test_scorer_policy_trains_and_predicts():
    env_fn = lambda: MosaicEnv(SCENARIOS["B2_heterogeneous"])
    tr = PPOTrainer(env_fn, mode="ppo", seed=0, arch="scorer"); tr.train(total_steps=1024, rollout=512)
    env = env_fn(); obs, info = env.reset(seed=0)
    assert tr.predict(obs, info["mask"]) in range(env.action_space.n)
    assert tr.diagnostics[-1]["explained_var_eng"] > -10  # finite critic signal

def test_adv_groupwise_flag_trains_and_records_group_advantages():
    env_fn = lambda: MosaicEnv(SCENARIOS["B2_heterogeneous"])
    tr = PPOTrainer(env_fn, mode="ppo", seed=0, adv_groupwise=True); tr.train(total_steps=1024, rollout=512)
    assert tr.adv_groupwise is True and "adv_meta" in tr.diagnostics[-1] and "adv_item" in tr.diagnostics[-1]

def test_lr_default_is_evidence_scoped():
    env_fn = lambda: MosaicEnv(SCENARIOS["B2_heterogeneous"])
    assert PPOTrainer(env_fn, mode="ppo", seed=0, arch="scorer").lr == 0.002
    assert PPOTrainer(env_fn, mode="ppo", seed=0, arch="recurrent").lr == 0.001
    assert PPOTrainer(env_fn, mode="lagrangian", seed=0, arch="scorer").lr == 0.001
    assert PPOTrainer(env_fn, mode="ppo", seed=0, arch="scorer", lr=0.001).lr == 0.001  # explicit wins

def test_scorer_is_default_flat_available():
    tr = PPOTrainer(lambda: MosaicEnv(SCENARIOS["B2_heterogeneous"]), mode="ppo", seed=0)
    assert tr.arch == "scorer"
    assert PPOTrainer(lambda: MosaicEnv(SCENARIOS["B2_heterogeneous"]), mode="ppo", seed=0, arch="flat").arch == "flat"
