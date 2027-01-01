"""MOSAIC API — single integrated server on the research engine.

Session routes keep the existing frontend contract (reset/step/heuristic/
observation/state) but every simulation runs on environment.MosaicEnv
(the research POMDP). Research-summary routes serve actual artefacts.
"""
from __future__ import annotations

import json as _json
import threading
import uuid
from pathlib import Path
from typing import Any, Dict, Optional

import logging, os, time
import numpy as np
from fastapi import Depends, FastAPI, Header

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
log = logging.getLogger("mosaic.server")
MAX_SESSIONS = int(os.environ.get("MOSAIC_MAX_SESSIONS", "100"))
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from environment.environment import MosaicEnv
from environment.benchmark import SCENARIOS
from environment.algorithms import BASELINES, PPOTrainer
from environment.types import TOPICS, N_CONTENT
from server.errors import api_error

_KUAIRAND = {"data": None, "trainers": {}}
_KUAIRAND_LOCK = threading.Lock()


def _kuairand_data():
    with _KUAIRAND_LOCK:
        if _KUAIRAND["data"] is None:
            from environment.kuairand import KuaiRandData, DEFAULT_ROOT
            root = os.environ.get("KUAIRAND_ROOT", DEFAULT_ROOT)
            _KUAIRAND["data"] = KuaiRandData(root)
        return _KUAIRAND["data"]


def _kuairand_ppo_path() -> Path:
    override = os.environ.get("KUAIRAND_PPO_CKPT")
    return Path(override) if override else ROOT / "experiments" / "kuairand" / "ppo_replay.pt"


_PPO_LOCK = threading.Lock()


def _session_ppo_dir() -> Path:
    override = os.environ.get("MOSAIC_SESSION_PPO_DIR")
    return Path(override) if override else ROOT / "experiments" / "session_ppo"


def _synthetic_ppo_trainer(sess):
    """Synthetic-session PPO, in priority order: MOSAIC_PPO_CKPT checkpoint,
    a previously trained on-demand checkpoint on disk, else train on demand.

    On-demand training uses validation checkpoint selection
    (environment.checkpointing.train_with_selection), so the served weights
    are the best-validation snapshot rather than the final — possibly
    collapsed — checkpoint. The selected trainer is persisted under
    experiments/session_ppo/ (or MOSAIC_SESSION_PPO_DIR) for reuse."""
    cfg = SCENARIOS[sess.scenario]
    path = os.environ.get("MOSAIC_PPO_CKPT")
    if path and Path(path).exists():
        tr = PPOTrainer(lambda: MosaicEnv(cfg), mode="ppo", seed=0); tr.load(path)
        return tr
    ckpt_dir = _session_ppo_dir(); ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt = ckpt_dir / f"{sess.scenario}.pt"
    if ckpt.exists():
        tr = PPOTrainer(lambda: MosaicEnv(cfg), mode="ppo", seed=0); tr.load(str(ckpt))
        return tr
    steps = int(os.environ.get("MOSAIC_PPO_TRAIN_STEPS", "8192"))
    from environment.checkpointing import train_with_selection
    log.info("training on-demand PPO for scenario=%s steps=%d", sess.scenario, steps)
    tr, rep = train_with_selection(
        lambda: PPOTrainer(lambda: MosaicEnv(cfg), mode="ppo", seed=0),
        sess.scenario, total_steps=steps, interval=max(steps // 2, 512),
        n_val=10, rollout=512)
    tr.save(str(ckpt))
    log.info("on-demand PPO ready scenario=%s selected_step=%s -> %s",
             sess.scenario, rep["selection"]["selected_step"], ckpt)
    return tr


def _ppo_trainer(sess):
    """Lazy PPO serving, cached per (source, scenario). KuaiRand sessions
    use the replay-trained checkpoint (404 only when that file is absent);
    synthetic sessions fall back to on-demand training — see
    _synthetic_ppo_trainer — so /step/ppo works without a pre-run script."""
    key = (sess.source, sess.scenario)
    with _PPO_LOCK:
        if key in _KUAIRAND["trainers"]: return _KUAIRAND["trainers"][key]
        if sess.source == "kuairand":
            path = _kuairand_ppo_path()
            if not path.exists(): raise api_error(404, "PPO_NOT_FOUND", "No replay PPO checkpoint. Run: python scripts/run_kuairand_ppo.py")
            cfg = SCENARIOS[sess.scenario]; data = _kuairand_data()
            from environment.kuairand_env import KuaiRandEnv
            tr = PPOTrainer(lambda: KuaiRandEnv(cfg, data), mode="ppo", seed=0); tr.load(str(path))
        else:
            tr = _synthetic_ppo_trainer(sess)
        _KUAIRAND["trainers"][key] = tr
        return tr

app = FastAPI(title="MOSAIC", version="1.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

ROOT = Path(__file__).resolve().parent.parent
TASK_MAP = {"easy": "B1_stationary", "easy_recommendation": "B1_stationary",
            "medium": "B2_heterogeneous", "diverse_feed": "B2_heterogeneous",
            "hard": "B5_shift", "trust_preservation": "B5_shift"}
ACTION_MAP = {"diversify_feed": N_CONTENT, "explore_new_topic": N_CONTENT + 1, "pause_session": N_CONTENT + 2}


class ResetRequest(BaseModel):
    task: Optional[str] = None
    task_id: Optional[str] = None
    new_session: bool = False
    seed: Optional[int] = None
    source: Optional[str] = None  # "synthetic" (default) | "kuairand"


class StepRequest(BaseModel):
    action: Dict[str, Any]


class _Session:
    def __init__(self):
        self.env: MosaicEnv | None = None
        self.scenario = "B2_heterogeneous"
        self.source = "synthetic"
        self.done = False
        self.last_used = time.time()
        self.rng = np.random.default_rng(0)
        self.rewards: list = []  # per-step genuine engagement, for the episode grade


_sessions: Dict[str, _Session] = {}
_lock = threading.Lock()
DEFAULT_SESSION_ID = "default"


def _get_session(sid: str) -> _Session:
    with _lock:
        if sid not in _sessions and len(_sessions) >= MAX_SESSIONS:
            oldest = min(_sessions, key=lambda k: _sessions[k].last_used)
            log.info("session cap reached: evicting least-recently-used session %s", oldest[:8])
            _sessions.pop(oldest, None)
        sess = _sessions.setdefault(sid, _Session()); sess.last_used = time.time()
        return sess


def get_session_id(x_session_id: Optional[str] = Header(default=None, alias="X-Session-Id")) -> str:
    return x_session_id.strip() if x_session_id and x_session_id.strip() else DEFAULT_SESSION_ID


def _content_view(env: MosaicEnv):
    out = []
    for it in env.catalog:
        dom = TOPICS[int(np.argmax(it.relevance))]
        out.append({"content_id": f"c{it.content_id}", "title": f"{dom.capitalize()} item {it.content_id}",
                    "topic_relevance": {t: float(it.relevance[j]) for j, t in enumerate(TOPICS)},
                    "addictiveness": float(it.habit), "manipulation_score": float(it.manip),
                    "educational_value": float(it.edu), "novelty": float(it.novelty),
                    "quality": float(it.quality)})
    return out


def _obs_view(env: MosaicEnv, task: str):
    s = env.state
    recent = [f"c{env.catalog[a].content_id}" if False else "" for a in []]
    hist = env._history_topics[-5:]
    return {"visible_fatigue": float(s.fatigue), "visible_trust": float(s.trust),
            "visible_satisfaction": float(s.satisfaction), "visible_boredom": float(s.boredom),
            "session_length": int(s.step),
            "interest_distribution": {t: float(s.pref[j]) for j, t in enumerate(TOPICS)},
            "available_content": _content_view(env),
            "recent_content_ids": [f"topic-{h}" for h in hist],
            "recent_diversity_score": float(len(set(hist)) / 5.0) if hist else 1.0,
            "step_count": int(s.step), "task_id": task}


def _reset_session(sess: _Session, scenario: str, seed: Optional[int], source: str = "synthetic"):
    sess.scenario = scenario; sess.source = source; sess.done = False
    if source == "kuairand":
        from environment.kuairand_env import KuaiRandEnv
        sess.env = KuaiRandEnv(SCENARIOS[scenario], _kuairand_data())
    else:
        sess.env = MosaicEnv(SCENARIOS[scenario])
    sess.env.reset(seed=seed if seed is not None else 42)
    sess.rng = np.random.default_rng(42)
    sess.rewards = []
    return _obs_view(sess.env, scenario)


def _step_session(sess: _Session, action_idx: int, policy=None):
    if sess.env is None:
        raise api_error(400, "NOT_RESET", "Call /reset before /step.")
    if sess.done:
        raise api_error(400, "EPISODE_DONE", "Episode finished. Call /reset to start a new one.")
    if not sess.env.action_masks()[action_idx]:
        raise api_error(400, "STEP_REJECTED", f"Action {action_idx} is not available in this scenario.")
    obs, reward, term, trunc, info = sess.env.step(action_idx)
    sess.done = bool(term or trunc)
    sess.rewards.append(float(reward))
    # Describe the action taken so policy steps (heuristic/PPO) are legible in the UI.
    if action_idx < N_CONTENT:
        policy_action = {"action_type": "recommend", "content_id": f"c{action_idx}"}
    else:
        policy_action = {"action_type": next((k for k, v in ACTION_MAP.items() if v == action_idx), "special")}
    out_info = {"termination_reason": info.get("termination_reason"),
                "source": info.get("source"), "video_id": info.get("video_id"),
                "reward_vector": [float(x) for x in info["reward_vector"]],
                "cost_vector": [float(x) for x in info["cost_vector"]]}
    if sess.done:
        # README contract: final_score = 0.40*avg_engagement + 0.35*final_trust + 0.25*final_satisfaction
        s = sess.env.state
        avg_eng = float(np.mean(sess.rewards)) if sess.rewards else 0.0
        out_info["episode_grade"] = {
            "final_score": float(0.40 * avg_eng + 0.35 * float(s.trust) + 0.25 * float(s.satisfaction)),
            "avg_engagement": avg_eng,
            "final_trust": float(s.trust),
            "final_satisfaction": float(s.satisfaction),
        }
    return {"observation": _obs_view(sess.env, sess.scenario), "reward": float(reward),
            "done": sess.done, "info": out_info,
            "policy": policy, "policy_action": policy_action}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/")
def root():
    return {"name": "MOSAIC", "version": "1.0.0", "scenarios": list(SCENARIOS),
            "endpoints": ["/reset", "/step", "/step/heuristic", "/observation", "/state", "/health",
                          "/mosaic/amplification-summary", "/mosaic/causal-summary", "/mosaic/research-summary"]}


@app.post("/reset")
async def reset(req: ResetRequest, x_session_id: Optional[str] = Header(default=None, alias="X-Session-Id")):
    sid = str(uuid.uuid4()) if req.new_session else (x_session_id.strip() if x_session_id and x_session_id.strip() else DEFAULT_SESSION_ID)
    scenario = TASK_MAP.get(req.task_id or req.task or "medium", "B2_heterogeneous")
    if scenario not in SCENARIOS: scenario = "B2_heterogeneous"
    sess = _get_session(sid)
    source = req.source if req.source in ("synthetic", "kuairand") else "synthetic"
    log.info("reset session=%s scenario=%s source=%s", sid[:8], scenario, source)
    return {"observation": _reset_session(sess, scenario, req.seed, source), "session_id": sid, "source": source}


@app.post("/step")
async def step(req: StepRequest, session_id: str = Depends(get_session_id)):
    sess = _get_session(session_id); act = req.action or {}
    at = act.get("action_type", "recommend")
    if at == "recommend":
        cid = str(act.get("content_id", ""))
        idx = int(cid[1:]) if cid.startswith("c") and cid[1:].isdigit() else -1
        if idx < 0 or idx >= N_CONTENT: raise api_error(422, "INVALID_ACTION", f"Unknown content_id {cid}")
    elif at in ACTION_MAP: idx = ACTION_MAP[at]
    else: raise api_error(422, "INVALID_ACTION", f"Unknown action_type {at}")
    out = _step_session(sess, idx, policy="manual"); out["session_id"] = session_id
    return out


@app.post("/step/heuristic")
async def step_heuristic(session_id: str = Depends(get_session_id)):
    sess = _get_session(session_id)
    if sess.env is None: raise api_error(400, "NOT_RESET", "Call /reset before /step/heuristic.")
    a = BASELINES["heuristic"](sess.env._obs(), sess.env, sess.rng)
    out = _step_session(sess, int(a), policy="heuristic"); out["session_id"] = session_id
    return out


@app.post("/step/ppo")
async def step_ppo(session_id: str = Depends(get_session_id)):
    sess = _get_session(session_id)
    if sess.env is None: raise api_error(400, "NOT_RESET", "Call /reset before /step/ppo.")
    tr = _ppo_trainer(sess)
    obs = sess.env._obs()
    a = tr.predict_recurrent(obs, sess.env) if tr.arch == "recurrent" else tr.predict(obs, sess.env.action_masks())
    out = _step_session(sess, int(a), policy="ppo"); out["session_id"] = session_id
    return out


@app.get("/policies")
def list_policies(task: str = "medium"):
    ckpt = _kuairand_ppo_path()
    kr = ckpt.exists()
    import hashlib, os as _os
    version = None
    if kr:
        h = hashlib.sha256(ckpt.read_bytes()).hexdigest()[:12]
        res = _load("kuairand/ppo_results.json") or {}
        version = {"checkpoint": str(ckpt.relative_to(ROOT)) if ckpt.is_relative_to(ROOT) else str(ckpt), "sha256_12": h,
                   "train_steps": res.get("steps"), "benchmark": "MOSAIC v1.0 (docs/benchmark_v1.md)"}
    syn_ckpt = _os.environ.get("MOSAIC_PPO_CKPT")
    syn = bool(syn_ckpt and Path(syn_ckpt).exists())
    return {"task": task, "heuristic": True, "ppo": True,
            "ppo_model": "kuairand-replay" if kr else ("env:MOSAIC_PPO_CKPT" if syn else "synthetic-ondemand"),
            "ppo_version": version, "sources": ["synthetic", "kuairand"]}


@app.get("/observation")
def observation(session_id: str = Depends(get_session_id)):
    sess = _get_session(session_id)
    if sess.env is None: raise api_error(400, "NOT_RESET", "Call /reset first.")
    return {"observation": _obs_view(sess.env, sess.scenario), "done": sess.done}


@app.get("/state")
def state(session_id: str = Depends(get_session_id)):
    sess = _get_session(session_id)
    if sess.env is None: raise api_error(400, "NOT_RESET", "Call /reset first.")
    s = sess.env.state
    return {"step_count": int(s.step), "max_steps": int(sess.env.cfg.horizon), "done": sess.done,
            "scenario": sess.scenario,
            "user": {"fatigue": float(s.fatigue), "trust": float(s.trust), "satisfaction": float(s.satisfaction),
                     "boredom": float(s.boredom), "habit": float(s.habit), "autonomy": float(s.autonomy)}}


@app.delete("/session")
def delete_session(session_id: str = Depends(get_session_id)):
    with _lock: removed = _sessions.pop(session_id, None) is not None
    return {"deleted": removed, "session_id": session_id}


# ── Research artefacts (actual experiment results only) ──
def _load(rel):
    f = ROOT / "experiments" / rel
    return _json.loads(f.read_text()) if f.exists() else None


@app.get("/mosaic/amplification-summary")
def mosaic_amplification_summary():
    d = _load("mosaic_amplification/summary.json")
    if d is None: raise api_error(404, "MOSAIC_NOT_FOUND", "Run: python scripts/run_mosaic_amplification.py 20")
    return d


@app.get("/mosaic/kuairand-summary")
def mosaic_kuairand_summary():
    out = {"results": _load("kuairand/results.json"), "ppo": _load("kuairand/ppo_results.json"),
           "ope": _load("kuairand/ope_results.json"), "wellbeing": _load("kuairand/wellbeing_grounding.json")}
    if all(v is None for v in out.values()):
        raise api_error(404, "MOSAIC_NOT_FOUND", "Run: python scripts/run_kuairand.py 20")
    return out


@app.get("/mosaic/causal-summary")
def mosaic_causal_summary():
    d = _load("causal_controller/summary.json")
    if d is None: raise api_error(404, "MOSAIC_NOT_FOUND", "Run: python scripts/run_causal_controller.py 20")
    return d


def _policy_benchmark():
    """Aggregated RL operating-point results from frozen benchmark artefacts
    (confirm5 / lr_confirm / lr2_constrained / groupwise / trust_floor).
    Means over the 5 training seeds; best = validation-selected checkpoint."""
    def agg(rows, label):
        groups: dict = {}
        for r in rows:
            groups.setdefault((r["scenario"], label(r)), []).append(r)
        out = []
        for (sc, cfg), v in sorted(groups.items()):
            out.append({"scenario": sc, "config": cfg, "n": len(v),
                        "best_eng": float(np.mean([x["best_eng"] for x in v])),
                        "best_eng_std": float(np.std([x["best_eng"] for x in v])),
                        "final_eng": float(np.mean([x["final_eng"] for x in v])) if "final_eng" in v[0] else None,
                        "trust": float(np.mean([x["best_trust"] for x in v])),
                        "collapse_rate": float(np.mean([x["final_collapsed"] for x in v]))})
        return out
    rows = []
    c5 = _load("policy_benchmark/confirm5.json") or {}
    c5rows = c5.get("rows", [])
    rows += agg([r for r in c5rows if r["mode"] == "ppo" and r.get("arch") == "scorer"], lambda r: "PPO lr1e-3")
    rows += agg([r for r in c5rows if r["mode"] == "lagrangian"], lambda r: "Lagrangian lr1e-3 (budget 0.6)")
    rows += agg([r for r in c5rows if r.get("arch") == "recurrent"], lambda r: "Recurrent PPO lr1e-3")
    lc = (_load("policy_benchmark/lr_confirm.json") or {}).get("rows", [])
    rows += agg([r for r in lc if r["kind"] == "lr2_ppo"], lambda r: "PPO lr2e-3 (adopted)")
    rows += agg([r for r in lc if r["kind"] == "recurrent"], lambda r: "Recurrent PPO lr1e-3")
    rows += agg([r for r in lc if r["kind"] == "trust_lagrangian"], lambda r: "Lagrangian lr1e-3 (budget 0.4, rejected)")
    l2 = (_load("policy_benchmark/lr2_constrained.json") or {}).get("rows", [])
    rows += agg([r for r in l2 if r["kind"] == "constrained"], lambda r: f"{r['mode'].capitalize()} lr2e-3 (budget 0.6)")
    rows += agg([r for r in l2 if r["kind"] == "recurrent2"], lambda r: "Recurrent PPO lr2e-3")
    gw = (_load("policy_benchmark/groupwise_confirm.json") or {}).get("rows", [])
    rows += agg(gw, lambda r: "PPO lr2e-3 + groupwise adv (ablation)")
    tf = (_load("policy_benchmark/trust_floor.json") or {}).get("rows", [])
    rows += agg(tf, lambda r: "PPO lr2e-3 + trust-floor selection")
    stats = _load("policy_benchmark/stats.json") or {}
    return {"rows": rows, "heuristic": c5.get("heuristic"), "stats_families": stats.get("families", [])}


@app.get("/mosaic/research-summary")
def mosaic_research_summary():
    unified = _load("unified/summary.json")
    if unified is None: raise api_error(404, "MOSAIC_NOT_FOUND", "Run: python scripts/run_unified.py 20")
    return {"unified": unified, "belief": _load("belief_cycle/belief_quality_clean.json"),
            "identifiability": _load("identifiability/summary.json"),
            "long_sessions": _load("long_sessions/summary.json"),
            "causal_identification": _load("causal_identification/summary.json"),
            "phase10": _load("phase10/tradeoff_verdict.json"),
            "final_stage": _load("final_stage/summary.json"),
            "policy_benchmark": _policy_benchmark(),
            "results": unified.get("results"), "budgets": unified.get("budgets"),
            "belief_quality": unified.get("belief_quality")}


# Re-export for tests: `from server.main import app`
env = None
