"""Server KuaiRand tests — hermetic by design.

These tests must run everywhere (including GitHub Actions, which checks out
only the git tree): the 46GB KuaiRand data directory and trained checkpoints
are gitignored and therefore never available to CI. Instead the fixture builds
a tiny on-disk KuaiRand dataset with the same shape as tests/test_kuairand.py,
points the server at it via KUAIRAND_ROOT / KUAIRAND_PPO_CKPT, and saves an
untrained PPO trainer state as the served checkpoint (the /step/ppo assertion
tests checkpoint *serving*, not policy quality). The real-data path is exercised
by scripts/run_kuairand*.py and tests/test_kuairand.py, not by the test suite.
"""
import pandas as pd
import pytest
from fastapi.testclient import TestClient

import server.main as server_main
from environment.algorithms import PPOTrainer
from environment.benchmark import SCENARIOS
from environment.kuairand import KuaiRandData
from environment.kuairand_env import KuaiRandEnv
from server.main import app


def _write_fixture_dataset(root):
    """Tiny KuaiRand-shaped dataset: <root>/data/{logs,users,videos}.csv."""
    data = root / "data"
    data.mkdir(parents=True)
    rows = []
    for u in range(6):
        for v in range(30):
            rows.append({"user_id": u, "video_id": v, "date": 20220425 + (v % 10),
                         "time_ms": v * 1000, "is_click": int(v % 6 == u % 6),
                         "is_like": int(v % 12 == 0), "is_follow": 0, "is_comment": 0,
                         "is_forward": 0, "is_hate": int(v == 7),
                         "long_view": int(v % 6 == u % 6),
                         "play_time_ms": 900 * (v % 6 == u % 6) + 50, "duration_ms": 1000})
    pd.DataFrame(rows).to_csv(data / "log_random_4_22_to_5_08_27k.csv", index=False)
    pd.DataFrame({"user_id": range(6), "user_active_degree": ["full_active"] * 6}).to_csv(
        data / "user_features_27k.csv", index=False)
    pd.DataFrame({"video_id": range(30), "tag": [str(v) for v in range(30)]}).to_csv(
        data / "video_features_basic_27k.csv", index=False)
    return root


@pytest.fixture()
def kr_client(tmp_path, monkeypatch):
    root = _write_fixture_dataset(tmp_path)
    data = KuaiRandData(str(root), load_tags=True)

    # A loadable PPO checkpoint for /step/ppo serving (untrained weights are
    # fine: the endpoint contract is load + predict, not policy quality).
    ckpt = tmp_path / "ppo_replay.pt"
    trainer = PPOTrainer(
        lambda: KuaiRandEnv(SCENARIOS["B2_heterogeneous"], data), mode="ppo", seed=0)
    trainer.save(str(ckpt))

    monkeypatch.setenv("KUAIRAND_ROOT", str(root))
    monkeypatch.setenv("KUAIRAND_PPO_CKPT", str(ckpt))
    with server_main._KUAIRAND_LOCK:
        previous = dict(server_main._KUAIRAND)
        server_main._KUAIRAND.update({"data": None, "trainers": {}})
    try:
        yield TestClient(app)
    finally:
        with server_main._KUAIRAND_LOCK:
            server_main._KUAIRAND.update(previous)


def test_kuairand_reset_heuristic_and_summary(kr_client):
    r = kr_client.post("/reset", json={"task": "medium", "source": "kuairand"},
                       headers={"X-Session-Id": "kr-test"})
    assert r.status_code == 200 and r.json()["source"] == "kuairand"
    h = kr_client.post("/step/heuristic", headers={"X-Session-Id": "kr-test"})
    assert h.status_code == 200 and h.json()["info"]["source"] in ("replay", "empirical", "meta")
    assert kr_client.get("/mosaic/kuairand-summary").status_code == 200
    policies = kr_client.get("/policies").json()
    assert policies["sources"] == ["synthetic", "kuairand"]
    assert policies["ppo"] is True  # fixture checkpoint is served, any machine


def test_kuairand_ppo_step_served(kr_client):
    kr_client.post("/reset", json={"task": "medium", "source": "kuairand"},
                   headers={"X-Session-Id": "kr-ppo"})
    p = kr_client.post("/step/ppo", headers={"X-Session-Id": "kr-ppo"})
    assert p.status_code == 200 and p.json()["policy"] == "ppo"
