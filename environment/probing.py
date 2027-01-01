"""Active preference probing: select recommendations that maximally
distinguish competing preference hypotheses (particle disagreement on
predicted genuine interest), subject to the same relevance floor used by
the causal controller. Frozen comparators (heuristic, tracking-exploitative)
live elsewhere; this is the active driver for identifiability experiments.
"""
from __future__ import annotations
import numpy as np
from environment.types import N_CONTENT
from environment import simulation as sim
from environment.causal_controller import make_belief


class ActiveProbingPolicy:
    def __init__(self, relevance_floor=0.7, belief_kind="tracking", seed=0):
        self.rho, self.belief_kind, self.seed = relevance_floor, belief_kind, seed
        self.belief = None; self._env_id = None; self._prev_action = None; self._prev_item = None
        self.last_decision = {}

    def __call__(self, obs, env, rng):
        if self._env_id != id(env) or self.belief is None:
            self.belief = make_belief(self.belief_kind, 12, self.seed)
            self._env_id = id(env); self._prev_action = None
        elif self._prev_action is not None:
            self.belief.advance(self._prev_action, self._prev_item, env._history_topics, obs)
        mask = env.action_masks(); scored = []
        for i, it in enumerate(env.catalog):
            if not mask[i]: continue
            gs = np.array([sim.genuine_interest(s, it) for _, s in self.belief.particles])
            scored.append({"action": i, "mean_g": float(np.average(gs, weights=self.belief.weights)),
                           "disagreement": float(np.sqrt(np.average((gs - gs.mean()) ** 2, weights=self.belief.weights)))})
        gmax = max(s["mean_g"] for s in scored) if scored else 0.0
        relevant = [s for s in scored if s["mean_g"] >= self.rho * gmax] or scored
        chosen = max(relevant, key=lambda s: s["disagreement"])
        self._prev_action = int(chosen["action"]); self._prev_item = env.catalog[chosen["action"]]
        self.last_decision = {**chosen, "gmax": gmax}
        return int(chosen["action"])
