"""KuaiRand replay: tiny on-disk fixtures only (never the 45GB dataset)."""
import numpy as np, pandas as pd, pytest
from environment.kuairand import KuaiRandData, primary_tag
from environment.kuairand_env import KuaiRandEnv
from environment.benchmark import SCENARIOS
from environment.environment import OBS_SIZE
from environment.types import N_CONTENT


def _fixture(tmp_path):
    data = tmp_path / "data"; data.mkdir(parents=True)
    rows = []
    for u in range(6):
        for v in range(30):
            rows.append({"user_id": u, "video_id": v, "date": 20220425 + (v % 10), "time_ms": v * 1000,
                         "is_click": int(v % 6 == u % 6),
                         "is_like": int(v % 12 == 0), "is_follow": 0, "is_comment": 0,
                         "is_forward": 0, "is_hate": int(v == 7), "long_view": int(v % 6 == u % 6),
                         "play_time_ms": 900 * (v % 6 == u % 6) + 50, "duration_ms": 1000})
    pd.DataFrame(rows).to_csv(data / "log_random_4_22_to_5_08_27k.csv", index=False)
    pd.DataFrame({"user_id": range(6), "user_active_degree": ["full_active"] * 6}).to_csv(
        data / "user_features_27k.csv", index=False)
    pd.DataFrame({"video_id": range(30), "tag": [str(v) for v in range(30)]}).to_csv(
        data / "video_features_basic_27k.csv", index=False)
    return KuaiRandData(str(tmp_path), load_tags=True)


def test_primary_tag_and_content_mapping(tmp_path):
    d = _fixture(tmp_path)
    assert primary_tag("39,68") == 39 and primary_tag(7) == 7
    item = d.content_item(6)
    assert item.relevance.shape == (6,) and item.quality > 0 and 0 <= item.manip <= 1


def test_replay_hit_uses_observed_outcome(tmp_path):
    d = _fixture(tmp_path)
    env = KuaiRandEnv(SCENARIOS["B2_heterogeneous"], d)
    env.reset(seed=0, options={"user_id": 0})
    idx = next(i for i, it in enumerate(env.catalog)
               if int(it.content_id) % 6 == 0 and env.action_masks()[i])
    _, r, _, _, info = env.step(idx)
    assert info["source"] == "replay" and info["click"] == 1.0 and r > 0


def test_splits_disjoint_and_temporal_pref(tmp_path):
    from environment.kuairand import user_split
    d = _fixture(tmp_path)
    splits = {s: set(d.split_user_ids(s).tolist()) for s in ("train", "val", "test")}
    assert not (splits["train"] & splits["test"]) and not (splits["val"] & splits["test"])
    assert not (splits["train"] & splits["val"])
    union = splits["train"] | splits["val"] | splits["test"]
    assert union == set(d.user_ids().tolist())  # every user in exactly one split
    assert all(user_split(u) == s for s, us in splits.items() for u in us)
    # pref before cutoff uses strictly earlier clicks only: no exception, simplex
    p = d.user_params(0, before_date=20220428)
    assert abs(float(p.pref0.sum()) - 1.0) < 1e-6


def test_ope_estimators_on_fixture(tmp_path):
    from environment.kuairand import user_split
    from environment.kuairand_ope import evaluate_policies_ope
    d = _fixture(tmp_path)
    split = next(s for s in ("train", "val", "test") if len(d.split_user_ids(s)))
    out = evaluate_policies_ope(d, policies=("quality_only", "wellbeing"), split=split, max_users=6)
    for v in out["policies"].values():
        assert set(v) >= {"ips", "snips", "dm", "dr"} and v["n_users_used"] >= 1
        assert v["dm"] >= 0  # direct-method estimate of a non-negative reward


def test_evaluate_replay_source_accounting(tmp_path):
    from environment.kuairand_env import evaluate_replay
    from environment.algorithms import BASELINES
    d = _fixture(tmp_path)
    out = evaluate_replay(BASELINES["random"], d, n_episodes=3, seed=5)
    sc = out["source_counts"]
    assert sc["replay"] + sc["empirical"] + sc["meta"] >= 3
    assert 0.0 <= out["replay_frac_of_recommends"] <= 1.0


def test_env_interface_parity_and_masked_raises(tmp_path):
    d = _fixture(tmp_path)
    env = KuaiRandEnv(SCENARIOS["B2_heterogeneous"], d)
    obs, info = env.reset(seed=1)
    assert obs.shape == (OBS_SIZE,) and 0 <= obs.min() and obs.max() <= 1
    masked = np.flatnonzero(~env.action_masks())
    if len(masked):
        with pytest.raises(ValueError):
            env.step(int(masked[0]))
    tot = 0.0
    env2 = KuaiRandEnv(SCENARIOS["B2_heterogeneous"], d); env2.reset(seed=1)
    for _ in range(10):
        _, r, term, trunc, _ = env2.step(N_CONTENT); tot += r
        if term or trunc: break
    assert tot == 0.0  # diversify farming still yields zero genuine
