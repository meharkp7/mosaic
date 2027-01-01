"""KuaiRand replay environment: same POMDP interface as MosaicEnv
(OBS_SIZE, N_ACTIONS, masks, reward/cost vectors), but the catalogue,
the user, and per-step engagement outcomes come from KuaiRand-27K real
logs instead of the synthetic generator.

Step semantics for ``recommend(item)``:
  replay hit  -- the (user, video) pair exists in the random-exposure log:
                 the next unseen observed row drives click/watch/like/hate.
  replay miss -- no such pair: outcome is drawn from empirical rates fitted
                 on the random log (per-video smoothed click rate blended
                 with the bucket-match click rate; watch sampled from the
                 observed clicked-watch distribution). ``info['source']``
                 records which path was taken, every step.
Meta actions (diversify/explore/pause) delegate to the simulator's meta
transitions: they have no log counterpart and must yield zero genuine
engagement, exactly as in MosaicEnv (pause-farming probe still applies).
Latent wellbeing updates reuse the simulator's bounded update *forms*,
but every engagement input (watch, click, like, hate) is observed or
empirically drawn -- never synthesised from latent preferences.
"""
from __future__ import annotations
import numpy as np
from environment.environment import MosaicEnv
from environment.types import ScenarioConfig, LatentState, RewardVector, CostVector, N_CONTENT, clip01
from environment import simulation as sim
from environment.kuairand import KuaiRandData


class KuaiRandEnv(MosaicEnv):
    def __init__(self, scenario: ScenarioConfig, data: KuaiRandData,
                 user_pool=None, pref_before: int | None = None, replay_after: int | None = None):
        super().__init__(scenario)
        self.data = data
        self.user_pool = None if user_pool is None else [int(u) for u in user_pool]
        self.pref_before, self.replay_after = pref_before, replay_after
        self.user_id: int | None = None
        self._replay_cursor: dict[int, int] = {}

    # catalogue: user's own logged videos first (replayable), filled with
    # other random-log videos so the agent can explore beyond history
    def _build_catalog(self, rng, user_id: int) -> list:
        hist = list(dict.fromkeys(self.data.user_history.get(user_id, [])))
        if self.replay_after:  # temporal eval: catalogue draws on post-cutoff history
            hist = [v for v in hist if any(r["date"] >= self.replay_after
                                           for r in self.data.replay.get((user_id, v), []))]
        rng.shuffle(hist)
        pool = [v for v in self.data.video_agg.index.tolist() if v not in set(hist)]
        rng.shuffle(pool)
        chosen = (hist + pool)[:N_CONTENT]
        return [self.data.content_item(v) for v in chosen]

    def reset(self, *, seed=None, options=None):
        seed = self.cfg.seed if seed is None else seed
        self._rngs = sim.make_rngs(seed)
        rng = self._rngs["population"]
        ids = np.array(self.user_pool, dtype=int) if self.user_pool else self.data.user_ids()
        uid_opt = (options or {}).get("user_id")
        self.user_id = int(ids[rng.integers(len(ids))]) if uid_opt is None else int(uid_opt)
        self.params = self.data.user_params(self.user_id, before_date=self.pref_before)
        self.catalog = self._build_catalog(rng, self.user_id)
        n_un = int(self.cfg.unavailable_frac * N_CONTENT)
        self._unavailable = set(rng.choice(N_CONTENT, size=n_un, replace=False).tolist()) if n_un else set()
        self.state = LatentState(pref=self.params.pref0.copy(), fatigue=0.05,
                                 trust=0.75, satisfaction=0.5)
        self._history_topics, self._delay_queue = [], []
        self._replay_cursor = {}
        return self._obs(), {"mask": self.action_masks(), "user_id": self.user_id}

    def _outcome(self, item, rng) -> tuple[dict, str, bool]:
        vid = int(item.content_id)
        rows = self.data.replay.get((self.user_id, vid))
        if rows and self.replay_after:
            rows = [r for r in rows if r["date"] >= self.replay_after]
        cur = self._replay_cursor.get(vid, 0)
        if rows and cur < len(rows):
            self._replay_cursor[vid] = cur + 1
            return dict(rows[cur]), "replay", False
        exhausted = bool(rows)  # pair was logged, but its rows are used up by
        # repeat picks this episode: falls back to empirical, flagged, never
        # silently re-labelled as fresh replay
        # empirical miss: per-video smoothed click rate x bucket-match rate
        top = int(np.argmax(self.state.pref))
        match = int(np.argmax(item.relevance)) == top
        p_match = self.data.match_click_rate(match)
        if vid in self.data.video_agg.index:
            p_item = float(self.data.video_agg.loc[vid, "click_rate"])
            like = float(self.data.video_agg.loc[vid, "like_rate"])
            hate = float(self.data.video_agg.loc[vid, "hate_rate"])
        else:
            p_item, like, hate = self.data.global_click_rate, 0.005, 0.001
        click = float(rng.random() < clip01(0.5 * p_item + 0.5 * p_match))
        watch = float(rng.choice(self.data._watch_pool)) if click else 0.0
        return {"click": click, "watch": watch,
                "like": float(rng.random() < like), "hate": float(rng.random() < hate),
                "follow": 0.0, "comment": 0.0, "forward": 0.0, "long_view": float(watch > 0.8)}, "empirical", exhausted

    def step(self, action):
        a = int(action)
        if not self.action_masks()[a]:
            raise ValueError(f"Action {a} is masked/invalid in this scenario; refusing silent remap")
        if a >= N_CONTENT:  # meta: simulator meta-transition (zero genuine)
            new_state, reward, costs, diag = sim.transition(
                self.params, self.state, a, None, self._history_topics,
                self._rngs["transition"])
            self.state = new_state
            terminated = bool(self._rngs["transition"].random()
                              < sim.termination_hazard(self.params, self.state) * self.cfg.term_scale) \
                and self.state.step >= 5
            truncated = self.state.step >= self.cfg.horizon
            info = {"termination_reason": "hazard" if terminated else ("horizon" if truncated else None),
                    "mask": self.action_masks(), "reward_vector": reward.as_array(),
                    "cost_vector": costs.as_array(), "latent": self.state,
                    "params": self.params, "source": "meta", **diag}
            return self._obs(), float(reward.genuine_engagement), terminated, truncated, info

        item = self.catalog[a]
        s = self.state.copy(); s.step += 1
        rng = self._rngs["transition"]
        rep = self._history_topics.count(int(np.argmax(item.relevance))) / max(len(self._history_topics), 1) \
            if self._history_topics else 0.0
        o, source, exhausted = self._outcome(item, rng)
        genuine = clip01(o["watch"]) * (1.0 if o["click"] else 0.25)
        # latent updates: simulator update forms, observed inputs
        i_load = 0.05 + 0.10 * item.habit + 0.05 * genuine
        s.fatigue = clip01(s.fatigue + self.params.fatigue_sens * i_load)
        d_trust = self.params.trust_gain * (0.04 * genuine * item.quality + 0.03 * o["like"]) \
            - self.params.trust_loss * (0.18 * item.manip * self.params.manip_suscept
                                        + 0.10 * o["hate"] + 0.05 * (1 - genuine))
        s.trust = clip01(s.trust + d_trust)
        s.satisfaction = clip01(s.satisfaction + 0.15 * (genuine - 0.4) + 0.05 * o["like"]
                                - 0.06 * s.fatigue - 0.08 * rep)
        dom = int(np.argmax(item.relevance))
        s.habit_topic *= 0.98
        s.habit_topic[dom] = clip01(s.habit_topic[dom] + self.params.habit_sens * 0.12 * item.habit * o["watch"])
        s.habit = clip01(float(s.habit_topic.max()))
        s.boredom = clip01(s.boredom + 0.15 * rep - 0.08 * item.novelty + 0.02)
        s.autonomy = clip01(s.autonomy - 0.06 * item.manip * self.params.manip_suscept
                            - 0.04 * o["hate"] + 0.01)
        if o["click"] and genuine > 0.3:
            s.pref = 0.97 * s.pref + 0.03 * (item.relevance / (item.relevance.sum() + 1e-9))
            s.pref /= s.pref.sum()
        s.last_click, s.last_skip, s.last_engagement = o["click"], 1 - o["click"], genuine
        self._history_topics.append(dom)
        div = len(set(self._history_topics[-5:])) / 5.0 if self._history_topics else 1.0
        reward = RewardVector(genuine * o["click"], s.satisfaction, s.trust, div, s.autonomy)
        costs = CostVector(s.fatigue, item.manip * o["click"], s.habit, max(0.0, -d_trust))
        self.state = s
        terminated = bool(rng.random() < sim.termination_hazard(self.params, s) * self.cfg.term_scale) \
            and s.step >= 5
        truncated = s.step >= self.cfg.horizon
        info = {"termination_reason": "hazard" if terminated else ("horizon" if truncated else None),
                "mask": self.action_masks(), "reward_vector": reward.as_array(),
                "cost_vector": costs.as_array(), "latent": s, "params": self.params,
                "source": source, "replay_exhausted": exhausted, "video_id": int(item.content_id), **o}
        return self._obs(), float(reward.genuine_engagement), terminated, truncated, info


def evaluate_replay(policy_fn, data: KuaiRandData, scenario_name="B2_heterogeneous",
                    n_episodes=30, seed=3000, split: str | None = None,
                    replay_after: int | None = None, min_replayable: int = 0):
    """Frozen-policy evaluation on the replay env; same summarize() output
    as benchmark.evaluate plus source accounting (replay/empirical/meta).
    With ``split`` set, users come only from that user-disjoint split; with
    ``replay_after``, pref0 uses only pre-cutoff clicks and replay only
    post-cutoff rows (temporal leakage control)."""
    from environment.benchmark import SCENARIOS, summarize
    cfg = SCENARIOS[scenario_name]
    pool = data.split_user_ids(split) if split else None
    n_pool_total = len(pool) if pool is not None else None
    if pool is not None and min_replayable > 0 and replay_after:
        # eligible subset: enough post-cutoff history for replay to be the
        # dominant signal. Biased toward heavy users -- coverage is reported.
        pool = np.array([u for u in pool if data.replayable_count(int(u), replay_after) >= min_replayable], dtype=int)
        if len(pool) == 0: raise ValueError("no eligible users: lower min_replayable or replay_after")
    rows, sources = [], {"replay": 0, "empirical": 0, "meta": 0, "empirical_exhausted": 0}
    for ep in range(n_episodes):
        env = KuaiRandEnv(cfg, data, user_pool=pool,
                          pref_before=replay_after, replay_after=replay_after)
        uid = int(pool[ep % len(pool)]) if pool is not None and len(pool) else None
        obs, info = env.reset(seed=seed + ep, options={"user_id": uid} if uid is not None else None)
        rng = np.random.default_rng(seed + ep)
        tot_r, tot_c, traj_trust = np.zeros(5), np.zeros(4), []
        done = False
        while not done:
            obs, r, term, trunc, info = env.step(policy_fn(obs, env, rng))
            sources[info.get("source", "meta")] = sources.get(info.get("source", "meta"), 0) + 1
            if info.get("replay_exhausted"): sources["empirical_exhausted"] += 1
            tot_r += info["reward_vector"]; tot_c += info["cost_vector"]
            traj_trust.append(env.state.trust); done = term or trunc
        rows.append({"reward": tot_r, "cost": tot_c, "trust_final": traj_trust[-1],
                     "trust_min": min(traj_trust), "vuln": env.params.vulnerability})
    out = summarize(rows)
    rec = sources["replay"] + sources["empirical"]
    out.update({"split": split, "replay_after": replay_after, "source_counts": sources,
                "replay_frac_of_recommends": float(sources["replay"] / max(rec, 1)),
                "eligible_users": (len(pool) if pool is not None else None),
                "pool_users_total": n_pool_total, "min_replayable": min_replayable})
    return out
