"""Stage 03: Gymnasium POMDP E=(S,A,O,T,Z,R,C,gamma).

Latent state never leaks into partial/noisy observations. Invalid (masked)
actions raise -- never silently remapped. info always carries reward/cost
vectors + latent state for LOGGING only (trainers must not read it as obs).
"""
from __future__ import annotations
import numpy as np, gymnasium as gym
from gymnasium import spaces
from environment.types import ScenarioConfig, LatentState, N_CONTENT, N_ACTIONS, K, clip01
from environment import simulation as sim

# obs layout: 8 scalars + K pref + N_CONTENT*(K+5) item (relevance+feats) + N_CONTENT recency + 3 flags
# Item relevance IS in the observation: catalog metadata is recommender-side
# knowledge in any real system; withholding it made item identity unlearnable.
OBS_SIZE = 8 + K + N_CONTENT * (K + 5) + N_CONTENT + 3


class MosaicEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, scenario: ScenarioConfig):
        super().__init__()
        self.cfg = scenario
        self.action_space = spaces.Discrete(N_ACTIONS)
        self.observation_space = spaces.Box(0, 1, shape=(OBS_SIZE,), dtype=np.float32)
        self._content_rng = sim.make_rngs(scenario.seed)["content"]
        self.catalog = sim.sample_content(self._content_rng)
        self._unavailable = set()
        self.state: LatentState | None = None
        self.params = None
        self._rngs = None
        self._history_topics: list[int] = []
        self._delay_queue: list = []

    def action_masks(self) -> np.ndarray:
        m = np.ones(N_ACTIONS, dtype=bool)
        for i in self._unavailable: m[i] = False
        return m

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        seed = self.cfg.seed if seed is None else seed
        self._rngs = sim.make_rngs(seed)
        self.params = sim.sample_user(self._rngs["population"],
                                      shift=self.cfg.pop_shift if (options or {}).get("shifted") else 0.0)
        self.catalog = sim.sample_content(self._rngs["content"])
        n_un = int(self.cfg.unavailable_frac * N_CONTENT)
        self._unavailable = set(self._rngs["content"].choice(N_CONTENT, size=n_un, replace=False).tolist()) if n_un else set()
        p = self.params
        self.state = LatentState(pref=p.pref0.copy(), fatigue=0.05, trust=0.75, satisfaction=0.5)
        self._history_topics, self._delay_queue = [], []
        return self._obs(), {"mask": self.action_masks(), "user_id": p.user_id}

    def step(self, action):
        a = int(action)
        if not self.action_masks()[a]:
            raise ValueError(f"Action {a} is masked/invalid in this scenario; refusing silent remap")
        abrupt = self.cfg.abrupt_at == self.state.step
        item = self.catalog[a] if a < N_CONTENT else None
        new_state, reward, costs, diag = sim.transition(
            self.params, self.state, a, item, self._history_topics,
            self._rngs["transition"], drift_rate=self.cfg.drift_rate, abrupt=abrupt)
        if item is not None: self._history_topics.append(int(np.argmax(item.relevance)))
        self.state = new_state
        terminated = bool(self._rngs["transition"].random() < sim.termination_hazard(self.params, self.state) * self.cfg.term_scale) \
            and self.state.step >= 5
        truncated = self.state.step >= self.cfg.horizon
        reason = "hazard" if terminated else ("horizon" if truncated else None)
        info = {"termination_reason": reason, "mask": self.action_masks(), "reward_vector": reward.as_array(),
                "cost_vector": costs.as_array(), "latent": self.state, "params": self.params, **diag}
        return self._obs(), float(reward.genuine_engagement), terminated, truncated, info

    def _obs(self):
        s, mode = self.state, self.cfg.obs_mode
        vec = np.zeros(OBS_SIZE, dtype=np.float32); ptr = 0
        hidden = mode != "oracle"
        # scalars: [F,T,S,B,A,H, last_click, last_eng] -- hidden wellbeing zeroed when not oracle
        scalars = [0, 0, s.satisfaction, s.boredom, 0, 0, s.last_click, s.last_engagement] if hidden \
            else [s.fatigue, s.trust, s.satisfaction, s.boredom, s.autonomy, s.habit, s.last_click, s.last_engagement]
        if mode == "noisy":  # Z: gaussian noise + missingness on observed scalars
            rng = self._rngs["observation"]
            scalars = [clip01(v + rng.normal(0, self.cfg.noise)) if rng.random() > self.cfg.missing_rate else 0.0
                       for v in scalars]
        vec[ptr:ptr+8] = scalars; ptr += 8
        pref_obs = np.zeros(K) if hidden else s.pref  # latent pref hidden in partial/noisy
        if mode == "partial": pref_obs = self._pref_estimate()
        vec[ptr:ptr+K] = pref_obs; ptr += K
        for it in self.catalog: vec[ptr:ptr+K+5] = np.concatenate([it.relevance, it.feats()]); ptr += K + 5
        recent = self._history_topics[-5:]
        for i, it in enumerate(self.catalog):
            vec[ptr] = 1.0 if recent and int(np.argmax(it.relevance)) in recent else 0.0; ptr += 1
        vec[ptr:ptr+3] = {"oracle": [1, 0, 0], "partial": [0, 1, 0], "noisy": [0, 0, 1]}[mode]; ptr += 3
        assert ptr == OBS_SIZE
        return vec

    def _pref_estimate(self):
        """Platform-visible preference proxy: exposure counts, not latent pref."""
        if not self._history_topics: return np.full(K, 1 / K, dtype=np.float32)
        counts = np.bincount(self._history_topics, minlength=K).astype(float)
        return (counts / counts.sum()).astype(np.float32)

    @property
    def uncertainty(self) -> float:
        """u in [0,1]: regime hiddenness (0 oracle, .5 partial, 1 noisy). Formal
        estimator v1 -- budget tightening in Stage 04 keys off this."""
        return {"oracle": 0.0, "partial": 0.5, "noisy": 1.0}[self.cfg.obs_mode]
