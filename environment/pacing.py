"""Session pacing / recovery scheduling (P2d fatigue mechanism, distinct
from the confirmed-negative paced episodic budget): a wrapper that inserts
pause/diversify on a schedule and on visible fatigue proxies, so recovery
is timed rather than budget-forecast. Observations only: obs[2]=satisfaction,
obs[3]=boredom, obs[7]=last_engagement (visible in every regime)."""
from __future__ import annotations
import numpy as np
from environment.types import N_CONTENT
from environment.algorithms import BASELINES


class PacingPolicy:
    def __init__(self, base="heuristic", pause_every=6, boredom_pause=0.6):
        self.base = BASELINES[base]; self.pause_every = pause_every
        self.boredom_pause = boredom_pause; self._steps = 0; self._env_id = None

    def __call__(self, obs, env, rng):
        if self._env_id != id(env) or (env.state is not None and env.state.step == 0):
            self._steps = 0; self._env_id = id(env)
        self._steps += 1
        if self.pause_every and self._steps % self.pause_every == 0:
            return N_CONTENT + 2  # pause: scheduled recovery
        if float(obs[3]) >= self.boredom_pause:
            return N_CONTENT  # diversify on visible boredom
        return int(self.base(obs, env, rng))
