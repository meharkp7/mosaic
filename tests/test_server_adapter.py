import pytest
from fastapi.testclient import TestClient
from server.main import app

@pytest.fixture()
def client():
    return TestClient(app)

def test_health_and_reset_step_flow(client):
    assert client.get("/health").json() == {"status": "ok"}
    r = client.post("/reset", json={"task": "medium"}, headers={"X-Session-Id": "t1"})
    assert r.status_code == 200
    obs = r.json()["observation"]
    assert obs["available_content"] and "visible_trust" in obs
    cid = obs["available_content"][0]["content_id"]
    s = client.post("/step", json={"action": {"action_type": "recommend", "content_id": cid}},
                    headers={"X-Session-Id": "t1"})
    assert s.status_code == 200 and "reward" in s.json()

def test_heuristic_step_and_summaries(client):
    client.post("/reset", json={"task": "medium"}, headers={"X-Session-Id": "t2"})
    h = client.post("/step/heuristic", headers={"X-Session-Id": "t2"})
    assert h.status_code == 200 and h.json()["policy"] == "heuristic"
    assert client.get("/mosaic/research-summary").status_code == 200
    assert client.get("/policies").json()["heuristic"] is True

def test_step_before_reset_rejected(client):
    s = client.post("/step", json={"action": {"action_type": "pause_session"}},
                    headers={"X-Session-Id": "never-reset"})
    assert s.status_code == 400
