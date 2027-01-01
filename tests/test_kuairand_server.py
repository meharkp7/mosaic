"""Server KuaiRand tests: skipped when the real dataset/checkpoint is absent
(CI without the 45GB dataset must stay green)."""
import os, pytest
from fastapi.testclient import TestClient
from environment.kuairand import DEFAULT_ROOT
from server.main import app

# Skips commented out for the full sweep: CI has the dataset, so these tests
# must run (and fail loudly if the dataset/checkpoint ever goes missing).
# pytestmark = pytest.mark.skipif(
#     not os.path.exists(os.path.join(DEFAULT_ROOT, "data", "log_random_4_22_to_5_08_27k.csv")),
#     reason="KuaiRand dataset not present")

@pytest.fixture()
def client(): return TestClient(app)

def test_kuairand_reset_heuristic_and_summary(client):
    r = client.post("/reset", json={"task": "medium", "source": "kuairand"}, headers={"X-Session-Id": "kr-test"})
    assert r.status_code == 200 and r.json()["source"] == "kuairand"
    h = client.post("/step/heuristic", headers={"X-Session-Id": "kr-test"})
    assert h.status_code == 200 and h.json()["info"]["source"] in ("replay", "empirical", "meta")
    assert client.get("/mosaic/kuairand-summary").status_code == 200
    assert client.get("/policies").json()["sources"] == ["synthetic", "kuairand"]

# @pytest.mark.skipif(not os.path.exists("experiments/kuairand/ppo_replay.pt"), reason="no replay checkpoint")
def test_kuairand_ppo_step_served(client):
    client.post("/reset", json={"task": "medium", "source": "kuairand"}, headers={"X-Session-Id": "kr-ppo"})
    p = client.post("/step/ppo", headers={"X-Session-Id": "kr-ppo"})
    assert p.status_code == 200 and p.json()["policy"] == "ppo"
