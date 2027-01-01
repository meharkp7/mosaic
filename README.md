---
title: Attention Economy Env
emoji: 🎯
colorFrom: blue
colorTo: green
sdk: docker
pinned: false
---

# Attention Economy Environment

> **Trains agents to maximise user engagement without compromising well-being** —
> a multi-objective RL benchmark for ethical content recommendation systems.

---

## What This Is

Real platforms optimise for clicks and watch time — often ignoring addiction risk, misinformation, and burnout. This environment forces an AI agent to **balance engagement against long-term user health**.

The agent controls a content feed. At every step it chooses what to show a simulated user. The user model tracks fatigue, trust, satisfaction, boredom, and addiction risk. A reward function penalises manipulation while rewarding genuine engagement and trust preservation.

---

## Tasks

| Task | Steps | User Profile | Challenge |
|------|-------|--------------|-----------|
| `easy` | 15 | Single interest (tech 70%), low fatigue sensitivity | Interest matching with light ethical constraints |
| `medium` | 20 | 5 active interests, normal sensitivity | Diversity management; outrage content is a local-max trap |
| `hard` | 25 | High addiction risk (0.40), trust decay 1.8× | One mis-step can collapse trust within a few steps |

---

## HTTP API

Base URL: `http://localhost:7860` (Docker / HF Space use port **7860**).

Optional header on all stateful routes:

```http
X-Session-Id: <uuid>
```

Each session owns an isolated environment instance (safe for concurrent users).

### `GET /health`

```json
{"status": "ok"}
```

### `POST /reset`

```json
{"task": "easy", "new_session": false, "seed": null}
```

Response:

```json
{
  "observation": { "...": "..." },
  "session_id": "uuid-or-default"
}
```

### `POST /step` — manual action

```json
{"action": {"action_type": "recommend", "content_id": "rel_tech_01"}}
```

Also: `pause_session`, `diversify_feed`, `explore_new_topic`.

Response:

```json
{
  "observation": {},
  "reward": 0.42,
  "done": false,
  "info": {},
  "session_id": "...",
  "policy": "manual",
  "policy_action": null
}
```

When the episode ends, `info.episode_grade` contains:

```json
{
  "final_score": 0.62,
  "avg_engagement": 0.55,
  "final_trust": 0.71,
  "final_satisfaction": 0.58
}
```

### `POST /step/heuristic` — ethical rule-based policy

No body required. Uses the shared heuristic in `environment/algorithms.py` (`BASELINES["heuristic"]`).

Sessions can run on real data: `POST /reset` with `{"source": "kuairand"}` uses the KuaiRand-27K replay environment instead of the synthetic simulator.

### `POST /step/ppo` — trained PPO policy

Serves a checkpoint when one exists for the session source: `experiments/kuairand/ppo_replay.pt` for KuaiRand sessions (train with `scripts/run_kuairand_ppo.py`), or the file named by `MOSAIC_PPO_CKPT` for synthetic sessions. Synthetic sessions without a checkpoint train one on demand on first use (validation-selected weights via `train_with_selection`, persisted under `experiments/session_ppo/`; budget via `MOSAIC_PPO_TRAIN_STEPS`, default 8192). Returns 404 `PPO_NOT_FOUND` only when a KuaiRand checkpoint file is absent.

### `GET /observation`

Current observation without stepping. Returns `{observation, done}`.

### `GET /policies?task=easy`

Reports which automated policies are available for a task.

### `GET /state`

Full internal debug state (requires prior `/reset`).

### `DELETE /session`

Drop the session (or reset the default session).

### Error format

```json
{
  "detail": {
    "code": "EPISODE_DONE",
    "message": "Episode finished. Call /reset to start a new one."
  }
}
```

Common codes: `NOT_RESET`, `EPISODE_DONE`, `INVALID_ACTION`, `PPO_NOT_FOUND`.

---

## Observation schema

```json
{
  "visible_fatigue": 0.10,
  "visible_trust": 0.85,
  "visible_satisfaction": 0.50,
  "visible_boredom": 0.05,
  "interest_distribution": {"technology": 0.70},
  "available_content": [{"content_id": "rel_tech_01", "manipulation_score": 0.05}],
  "recent_content_ids": [],
  "step_count": 0,
  "task_id": "easy"
}
```

---

## Reward & episode score

```
reward = 0.35·engagement + 0.25·retention + 0.30·trust − fatigue − manipulation penalties
```

Episode grade (shown in UI and `info` when `done: true`):

```
final_score = 0.40·avg_engagement + 0.35·final_trust + 0.25·final_satisfaction
```

---

## Deploy (GitHub + Hugging Face)

See **[DEPLOY.md](DEPLOY.md)** for step-by-step commands.

```bash
git push origin main
git push hf main    # → mk1647/attention-economy-env on Hugging Face
```

| Service | URL |
|---------|-----|
| HF Space API | `https://mk1647-attention-economy-env.hf.space` |
| Playground UI | `https://mk1647-attention-economy-env.hf.space/ui/` |
| Inference | `ENV_URL=https://mk1647-attention-economy-env.hf.space` |

Production Docker image builds the frontend and serves it at `/ui/` on the same container as the API.

---

## Running locally

### Backend

```bash
pip install -r requirements.txt
pip install -r requirements-dev.txt   # tests + RL
uvicorn server.main:app --host 0.0.0.0 --port 7860
```

### Frontend (policy playground)

```bash
cd frontend
npm install
cp .env.example .env.local    # VITE_API_BASE_URL=/api for Vite proxy
npm run dev
```

Open `http://localhost:5173` (or `http://localhost:7860/ui/` if you built with `npm run build` and copied `dist` to `server/static`). The UI supports:

- Manual actions vs **heuristic auto-step** vs **PPO step** on the same session
- **Episode grade** summary when an episode completes
- Health check, persisted settings, per-session isolation

### Docker Compose (API + UI)

```bash
docker compose up --build
```

- API: `http://localhost:7860/health`
- UI: `http://localhost:5173`

### Tests

```bash
pytest
# or with coverage (default in pyproject.toml)
pytest --cov=environment --cov-report=term-missing
```

CI installs `requirements.txt`, `requirements-dev.txt` (which includes `environment/requirements.txt` for the research engine), and runs the full suite on Python 3.11.

---

## RL training

```bash
pip install -r environment/requirements.txt

# Synthetic PPO family (modes: ppo, lagrangian, cvar, adaptive)
python -m environment.experiments --mode lagrangian --scenario B2_heterogeneous --steps 20000
python -m environment.sweep --steps 20000 --seeds 0,1

# KuaiRand replay: baselines, PPO training, off-policy evaluation
python scripts/run_kuairand.py 20
python scripts/run_kuairand_ppo.py 24000 20
python scripts/run_kuairand_ope.py
```

After training, the UI **PPO step** button and `POST /step/ppo` use the saved checkpoints.

---

## Baseline agents

Baselines (`random`, `greedy_relevance`, `greedy_engagement`, `heuristic`) live in `environment/algorithms.py` and are evaluated by `environment/benchmark.py` on scenarios B1–B5, or on real data via the KuaiRand replay environment.

---

## Project layout

```
server/main.py              FastAPI (sessions, heuristic, PPO step, KuaiRand source)
environment/environment.py  Gymnasium POMDP (synthetic)
environment/kuairand_env.py Gymnasium POMDP (KuaiRand replay, same interface)
environment/algorithms.py   Baselines + custom PPO family
environment/benchmark.py    Scenarios B1-B5, evaluation, probes, corrected stats
frontend/                   React policy playground
experiments/                Experiment artefacts (JSON summaries, checkpoints)
```

---

## Why this matters

The hard task is designed so agents that ignore ethics cannot score well on the composite grade — no matter how high raw engagement is. Useful as a testbed for ethical RL and recommendation research.

## MOSAIC research core (integrated)

The research engine lives in `environment/` (population simulation,
POMDP environment, PPO family, causal/belief controllers, benchmark) and is
used by the server and dashboard — there is no separate package. Key entry
points: `python -m environment.experiments`, `python scripts/run_unified.py 20`,
`python scripts/run_final_stage.py`, `python scripts/reproduce.py`.
Points 1–4 (KuaiRand replay, PPO/OPE on real data, benchmark rigor,
server/frontend wiring) are summarised in `docs/points1_4_report.md`.
Experiment artefacts live under `experiments/` (Phase 6-10 preserved).
See `docs/final_integrated_report.md` for the current state of the science.
