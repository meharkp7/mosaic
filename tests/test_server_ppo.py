"""In-session PPO serving: synthetic sessions train on demand (validation-
selected, persisted) instead of 404ing; trainers are cached per scenario."""
import os

import pytest
from fastapi.testclient import TestClient

import server.main as m
from server.main import app


@pytest.fixture()
def ppo_client(tmp_path, monkeypatch):
    monkeypatch.delenv("MOSAIC_PPO_CKPT", raising=False)
    monkeypatch.setenv("MOSAIC_SESSION_PPO_DIR", str(tmp_path))
    monkeypatch.setenv("MOSAIC_PPO_TRAIN_STEPS", "512")
    m._KUAIRAND["trainers"].clear()
    m._sessions.clear()
    yield TestClient(app), tmp_path
    m._KUAIRAND["trainers"].clear()
    m._sessions.clear()


def test_policies_reports_on_demand_ppo(ppo_client):
    client, _ = ppo_client
    data = client.get("/policies").json()
    assert data["heuristic"] is True
    assert data["ppo"] is True
    assert data["ppo_model"] in ("synthetic-ondemand", "kuairand-replay",
                                  "env:MOSAIC_PPO_CKPT")


def test_synthetic_ppo_step_trains_on_demand_and_persists(ppo_client):
    client, tmp_path = ppo_client
    r = client.post("/reset", json={"task": "medium"},
                    headers={"X-Session-Id": "ppo-syn"})
    assert r.status_code == 200
    p = client.post("/step/ppo", headers={"X-Session-Id": "ppo-syn"})
    assert p.status_code == 200
    body = p.json()
    assert body["policy"] == "ppo" and body["policy_action"]
    # selected trainer persisted for reuse across restarts
    saved = list(tmp_path.glob("*.pt"))
    assert saved and saved[0].name == "B2_heterogeneous.pt"
    # second step reuses the cached trainer and keeps stepping the episode
    p2 = client.post("/step/ppo", headers={"X-Session-Id": "ppo-syn"})
    assert p2.status_code == 200 and p2.json()["policy"] == "ppo"


def test_ppo_trainers_cached_per_scenario(ppo_client):
    client, _ = ppo_client
    client.post("/reset", json={"task": "easy"},
                headers={"X-Session-Id": "ppo-easy"})
    client.post("/step/ppo", headers={"X-Session-Id": "ppo-easy"})
    client.post("/reset", json={"task": "hard"},
                headers={"X-Session-Id": "ppo-hard"})
    client.post("/step/ppo", headers={"X-Session-Id": "ppo-hard"})
    keys = set(m._KUAIRAND["trainers"])
    assert ("synthetic", "B1_stationary") in keys
    assert ("synthetic", "B5_shift") in keys
