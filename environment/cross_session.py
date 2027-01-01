"""Cross-session retention/recovery (P3d): users no longer reset fully
per episode. The same user (same UserParams) returns for successive
sessions; latent wellbeing carries over decayed by a between-session gap:
fatigue/habit decay toward baseline, trust/satisfaction persist partially.
Catalogue and masks are re-drawn per session as in MosaicEnv."""
from __future__ import annotations
import numpy as np
from environment.environment import MosaicEnv
from environment.types import LatentState, clip01
from environment import simulation as sim


class CrossSessionEnv(MosaicEnv):
    def __init__(self, scenario, gap_hours: float = 12.0):
        super().__init__(scenario)
        self.gap_hours = gap_hours
        self._user_params = None
        self._carry: LatentState | None = None
        self.session_index = 0

    def new_user(self):
        self._user_params = None; self._carry = None; self.session_index = 0

    def reset(self, *, seed=None, options=None):
        if (options or {}).get("new_user"): self.new_user()
        seed = self.cfg.seed if seed is None else seed
        self._rngs = sim.make_rngs(seed)
        if self._user_params is None:
            self._user_params = sim.sample_user(self._rngs["population"],
                                                shift=self.cfg.pop_shift if (options or {}).get("shifted") else 0.0)
        self.params = self._user_params
        self.catalog = sim.sample_content(self._rngs["content"])
        n_un = int(self.cfg.unavailable_frac * 24)
        from environment.types import N_CONTENT
        self._unavailable = set(self._rngs["content"].choice(N_CONTENT, size=n_un, replace=False).tolist()) if n_un else set()
        p = self.params
        if self._carry is None:
            self.state = LatentState(pref=p.pref0.copy(), fatigue=0.05, trust=0.75, satisfaction=0.5)
        else:
            c = self._carry; gap = float(self.gap_hours)
            decay = float(np.exp(-gap / 24.0))  # one-day time constant
            self.state = LatentState(
                pref=c.pref.copy(),
                fatigue=clip01(0.05 + (c.fatigue - 0.05) * decay),
                trust=clip01(0.75 + (c.trust - 0.75) * (0.5 + 0.5 * decay)),
                satisfaction=clip01(0.5 + (c.satisfaction - 0.5) * decay),
                boredom=0.05, habit=clip01(c.habit * decay),
                habit_topic=c.habit_topic.copy() * decay,
                autonomy=clip01(0.7 + (c.autonomy - 0.7) * decay))
        self._history_topics, self._delay_queue = [], []
        self.session_index += 1
        return self._obs(), {"mask": self.action_masks(), "user_id": p.user_id,
                             "session_index": self.session_index}

    def step(self, action):
        obs, r, term, trunc, info = super().step(action)
        if term or trunc: self._carry = self.state.copy()
        return obs, r, term, trunc, info


def run_cross_session(policy_fn, scenario="B2_heterogeneous", n_users=10, n_sessions=3, gap_hours=12.0, seed0=7000):
    """Sequential sessions per user vs fresh-user control (new_user each)."""
    from environment.benchmark import SCENARIOS
    def one(persistent: bool):
        finals = []
        for u in range(n_users):
            env = CrossSessionEnv(SCENARIOS[scenario], gap_hours=gap_hours)
            per = []
            for s in range(n_sessions):
                obs, info = env.reset(seed=seed0 + u * 10 + s, options={"new_user": not persistent and s == 0} if not persistent else ({"new_user": True} if s == 0 else None))
                if not persistent and s > 0: env.new_user(); obs, info = env.reset(seed=seed0 + u * 10 + s)
                rng = np.random.default_rng(seed0 + u); tot, done = 0.0, False
                while not done:
                    obs, r, t, tr, info = env.step(policy_fn(obs, env, rng)); tot += r; done = t or tr
                per.append({"eng": tot, "trust": float(env.state.trust), "fatigue": float(env.state.fatigue),
                            "habit": float(env.state.habit)})
            finals.append(per)
        return finals
    persist, fresh = one(True), one(False)
    def agg(x): return {"eng_last": float(np.mean([u[-1]["eng"] for u in x])),
                        "trust_last": float(np.mean([u[-1]["trust"] for u in x])),
                        "fatigue_last": float(np.mean([u[-1]["fatigue"] for u in x])),
                        "habit_last": float(np.mean([u[-1]["habit"] for u in x])),
                        "eng_trend": [float(np.mean([u[s]["eng"] for u in x])) for s in range(n_sessions)]}
    return {"persistent": agg(persist), "fresh": agg(fresh), "gap_hours": gap_hours, "n_sessions": n_sessions}
