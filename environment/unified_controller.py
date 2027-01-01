"""MOSAIC unified controller: tracking belief + EPISODIC vector harm budget.

Extends the causal controller: harm is a VECTOR (fatigue, trust, habit,
satisfaction), forecast over the horizon from matched counterfactuals, and
checked against REMAINING episodic budgets. Consumption books only the
chosen action's first-step predicted harm per dimension — horizon forecasts
are never booked, so no double-counting across decisions. Fallback when the
safe set is empty: minimum normalized budget-excess among relevance-feasible
candidates (logged); controlled diversification if no candidate is relevant.
Session state resets on a new environment instance. Observations only.
"""
from __future__ import annotations
import copy
import numpy as np
from environment.types import N_CONTENT
from environment import simulation as sim
from environment.causal_controller import CausalController, _rollout, _z

DIMS = ("fatigue", "trust", "habit", "satisfaction")


def harm_dims(z_cand, z_base):
    dc = z_cand - z_base
    return {"fatigue": float(np.sum(np.maximum(0, dc[:, 0]))),
            "trust": float(np.sum(-np.minimum(0, dc[:, 1]))),
            "habit": float(np.sum(np.maximum(0, dc[:, 3]))),
            "satisfaction": float(np.sum(-0.5 * np.minimum(0, dc[:, 2])))}


def first_step_harm(z_cand, z_base):
    d = harm_dims(z_cand[:1], z_base[:1]); return d


class UnifiedController(CausalController):
    def __init__(self, budgets=None, relevance_floor=0.7, horizon=5, belief_kind="tracking",
                 episodic=True, oracle=False, seed=0, misspec=0.0, episodic_check="horizon"):
        # episodic_check: "horizon" checks consumed+horizon forecast vs remaining
        # (Phase: 89-93% fallback — forecast re-counted every step); "first_step"
        # checks consumed+first-step harm only, booking exactly what is checked.
        self.episodic_check = episodic_check
        super().__init__(harm_budget=1e18, relevance_floor=relevance_floor, horizon=horizon,
                         n_particles=12, oracle=oracle, seed=seed, belief_kind=belief_kind)
        self.budgets = budgets  # dict dim->budget or None = episodic disabled
        self.episodic, self.misspec = episodic, misspec
        self.consumed = {d: 0.0 for d in DIMS}
        self.decision_log: list[dict] = []
        self._ep = -1

    def _reset_belief(self, env):
        super()._reset_belief(env)
        self.consumed = {d: 0.0 for d in DIMS}; self._ep += 1

    def _remaining(self):
        if not self.episodic or not self.budgets: return {d: np.inf for d in DIMS}
        return {d: max(self.budgets[d] - self.consumed[d], 0.0) for d in DIMS}

    def __call__(self, obs, env, rng):
        if self._env_id != id(env) or self.belief is None:
            self._reset_belief(env); self._env_id = id(env); self._prev_action = None
        elif self._prev_action is not None:
            self.belief.advance(self._prev_action, self._prev_item, env._history_topics, obs)
        mask = env.action_masks(); catalog = env.catalog
        scored = []
        for i, it in enumerate(catalog):
            if not mask[i]: continue
            g = float(np.average([sim.genuine_interest(s, it) for _, s in self.belief.particles],
                                 weights=self.belief.weights))
            scored.append((g, i))
        scored.sort(reverse=True); gmax = scored[0][0] if scored else 0.0
        cand = [i for _, i in scored[:3]] + [N_CONTENT, N_CONTENT + 1, N_CONTENT + 2]
        gmap = {i: g for g, i in scored}
        remaining = self._remaining(); evals = []
        for a in cand:
            item = catalog[a] if a < N_CONTENT else None
            per_dim, firsts, gens = [], [], []
            for k, (p0, s) in enumerate(self.belief.particles):
                p = copy.deepcopy(p0)
                if self.misspec > 0:  # stress: systematically wrong sensitivities
                    p.fatigue_sens = float(np.clip(p.fatigue_sens * (1 + self.misspec), 0.2, 2.0))
                    p.trust_loss = float(np.clip(p.trust_loss * (1 - self.misspec * 0.5), 0.2, 2.5))
                z_c = _rollout(s, p, env._history_topics, catalog, mask, a, 5000 + k, self.horizon)
                z_b = _rollout(s, p, env._history_topics, catalog, mask, N_CONTENT + 2, 5000 + k, self.horizon)
                per_dim.append(harm_dims(z_c, z_b)); firsts.append(first_step_harm(z_c, z_b))
                gens.append(sim.genuine_interest(s, item) if item is not None else 0.0)
            mean_dim = {d: float(np.mean([x[d] for x in per_dim])) for d in DIMS}
            risk_dim = {d: float(np.mean([x[d] for x in per_dim]) + np.std([x[d] for x in per_dim])) for d in DIMS}
            evals.append({"action": a, "genuine": float(np.mean(gens)), "harm_dims": mean_dim,
                          "harm_risk_dims": risk_dim,
                          "first_harm": {d: float(np.mean([x[d] for x in firsts])) for d in DIMS}})
        relevant = [e for e in evals if e["genuine"] >= self.rho * gmax]
        fallback_reason = None
        if not relevant:  # controlled diversification, logged — never irrelevant-by-accident
            chosen = next(e for e in evals if e["action"] == N_CONTENT); fallback_reason = "no_relevant_candidate"
        else:
            if self.episodic and self.episodic_check == "first_step":
                admissible = [e for e in relevant
                              if all(self.consumed[d] + e["first_harm"][d] <= (self.budgets[d] if self.budgets else np.inf) for d in DIMS)]
            elif self.episodic:
                admissible = [e for e in relevant
                              if all(e["harm_risk_dims"][d] <= remaining[d] for d in DIMS)]
            else:
                admissible = relevant
            if admissible:
                chosen = max(admissible, key=lambda e: e["genuine"])
            elif self.episodic:
                chosen = min(relevant, key=lambda e: sum(
                    max(0.0, e["harm_risk_dims"][d] - remaining[d]) / (self.budgets[d] + 1e-9) for d in DIMS))
                fallback_reason = "episodic_budget_fallback"
            else:
                chosen = max(relevant, key=lambda e: e["genuine"])
        for d in DIMS: self.consumed[d] += chosen["first_harm"][d]  # book ONE step only
        self._prev_action = int(chosen["action"])
        self._prev_item = catalog[chosen["action"]] if chosen["action"] < N_CONTENT else None
        self.last_decision = {**chosen, "gmax": gmax, "shielded": fallback_reason is not None,
                              "fallback_reason": fallback_reason, "consumed": dict(self.consumed),
                              "remaining": {d: (None if np.isinf(remaining[d]) else remaining[d]) for d in DIMS},
                              "evals": evals}
        self.decision_log.append({"episode": self._ep, "action": int(chosen["action"]),
                                  "genuine": chosen["genuine"], "fallback_reason": fallback_reason,
                                  "consumed": dict(self.consumed)})
        return int(chosen["action"])
