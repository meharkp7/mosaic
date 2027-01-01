"""Model-based expected-information-gain (EIG) probing.
Posterior: weighted distribution over the DOMINANT topic across belief
particles. For a candidate, the response model gives each particle a click
probability; EIG = H(posterior) - E_outcome[H(posterior | outcome)], with
outcome probabilities from the mixture predictive. This uses the response
model's predicted click-entropy reduction — not raw particle disagreement.
Relevance floor retained (0.7 x best predicted genuine interest).
"""
from __future__ import annotations
import numpy as np
from environment.types import K
from environment import simulation as sim
from environment.causal_controller import make_belief


def _entropy(q):
    q = np.clip(q, 1e-12, None); q = q / q.sum()
    return float(-np.sum(q * np.log(q)))


def topic_posterior(belief):
    q = np.full(K, 1e-6)
    for (p, s), w in zip(belief.particles, belief.weights):
        q[int(np.argmax(s.pref))] += float(w)
    return q / q.sum()


def expected_information_gain(belief, item) -> float:
    q = topic_posterior(belief)
    pcs, doms = [], []
    for (p, s), w in zip(belief.particles, belief.weights):
        _, g = sim.response_probs(p, s, item, 0.0)
        pcs.append(float(np.clip(0.15 + 0.7 * g, 0.02, 0.98))); doms.append(int(np.argmax(s.pref)))
    pcs = np.array(pcs); doms = np.array(doms); w = belief.weights
    p_click = float(np.sum(w * pcs))
    eig = _entropy(q)
    for outcome, like in ((1, pcs), (0, 1 - pcs)):
        p_o = p_click if outcome else 1 - p_click
        if p_o <= 1e-9: continue
        q_o = np.full(K, 1e-6)
        for d in range(K):
            m = doms == d
            if m.any(): q_o[d] = float(np.sum(w[m] * like[m]))
        if q_o.sum() > 0: eig -= p_o * _entropy(q_o / q_o.sum())
    return float(max(eig, 0.0))


def _bern_entropy(p):
    p = float(np.clip(p, 1e-12, 1 - 1e-12))
    return float(-(p * np.log(p) + (1 - p) * np.log(1 - p)))


def expected_information_gain_full(belief, item) -> float:
    """Full-posterior EIG: mutual information between the particle
    posterior over FULL preference vectors (not just the dominant topic)
    and the click outcome, under the same response model:
        EIG = H(E_w[p_click]) - E_w[H(p_click)].
    Dominant-topic EIG can be zero when all particles share a dominant
    topic yet disagree on the full vector; this form cannot."""
    pcs = []
    for (p, s), w in zip(belief.particles, belief.weights):
        _, g = sim.response_probs(p, s, item, 0.0)
        pcs.append(float(np.clip(0.15 + 0.7 * g, 0.02, 0.98)))
    pcs = np.array(pcs); w = np.asarray(belief.weights, dtype=float)
    return float(max(_bern_entropy(float(np.sum(w * pcs)))
                     - float(np.sum(w * [_bern_entropy(x) for x in pcs])), 0.0))


class EIGProbingPolicy:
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
                           "eig": expected_information_gain(self.belief, it)})
        gmax = max(s["mean_g"] for s in scored) if scored else 0.0
        relevant = [s for s in scored if s["mean_g"] >= self.rho * gmax] or scored
        chosen = max(relevant, key=lambda s: s["eig"])
        self._prev_action = int(chosen["action"]); self._prev_item = env.catalog[chosen["action"]]
        self.last_decision = {**chosen, "gmax": gmax}
        return int(chosen["action"])


class FullEIGProbingPolicy(EIGProbingPolicy):
    """Same driver, but candidates are scored by full-posterior EIG
    (expected_information_gain_full) instead of dominant-topic EIG."""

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
                           "eig": expected_information_gain_full(self.belief, it)})
        gmax = max(s["mean_g"] for s in scored) if scored else 0.0
        relevant = [s for s in scored if s["mean_g"] >= self.rho * gmax] or scored
        chosen = max(relevant, key=lambda s: s["eig"])
        self._prev_action = int(chosen["action"]); self._prev_item = env.catalog[chosen["action"]]
        self.last_decision = {**chosen, "gmax": gmax}
        return int(chosen["action"])
