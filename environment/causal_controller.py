"""MOSAIC causal belief-aware feedback controller (research stage).

Design targets the two measured failures of the amplification shield:
(1) it planned on simulator state -> here a PARTICLE BELIEF over user params
    and latent wellbeing is maintained from observations only;
(2) raw state divergence rewarded irrelevant items -> here the constrained
    quantity is the CAUSAL, harm-directional effect of a candidate vs a neutral
    (pause) trajectory under matched seeds, and candidates must clear a
    RELEVANCE FLOOR (predicted genuine interest within rho of the best) before
    harm is even considered, so trust cannot be protected by irrelevance.
"""
from __future__ import annotations
import copy
import numpy as np
from environment.types import N_CONTENT, K, LatentState
from environment import simulation as sim


def _z(state):
    return np.array([state.fatigue, state.trust, state.satisfaction, state.habit,
                     state.boredom, state.autonomy], dtype=float)


def harm_trajectory(z_cand: np.ndarray, z_base: np.ndarray) -> float:
    """Sum over horizon of harm-directional deltas only (fatigue/habit up,
    trust/satisfaction down). Beneficial movement never counts as harm."""
    dc = z_cand - z_base
    harm = (np.maximum(0, dc[:, 0]) - np.minimum(0, dc[:, 1])
            + np.maximum(0, dc[:, 3]) - 0.5 * np.minimum(0, dc[:, 2]))
    return float(np.sum(harm))


def _rollout(state0, params, history0, catalog, mask, first_action, seed, horizon):
    from environment.amplification import _greedy_engagement_action
    rngs = sim.make_rngs(seed); state = state0.copy(); hist = list(history0); zs = []
    for h in range(horizon):
        a = first_action if h == 0 else _greedy_engagement_action(state, hist, catalog, mask)
        item = catalog[a] if a < N_CONTENT else None
        state, _, _, _ = sim.transition(params, state, a, item, hist, rngs["transition"])
        if item is not None: hist.append(int(np.argmax(item.relevance)))
        zs.append(_z(state))
    return np.array(zs)


class BeliefState:
    """Particles: (UserParams, LatentState) advanced by the REAL action taken,
    weighted by how well each particle predicted the observed click/engagement."""

    def __init__(self, n_particles=6, seed=0):
        self.n = n_particles; self.rng = np.random.default_rng(seed)
        self.particles = [self._sample() for _ in range(n_particles)]
        self.weights = np.full(n_particles, 1.0 / n_particles)
        self._rngs = [sim.make_rngs(seed + 17 * i) for i in range(n_particles)]

    def _sample(self):
        p = sim.sample_user(self.rng, user_id=-1)
        s = LatentState(pref=p.pref0.copy(), fatigue=float(self.rng.uniform(0, 0.2)),
                        trust=float(self.rng.uniform(0.6, 0.9)), satisfaction=0.5,
                        boredom=float(self.rng.uniform(0, 0.15)))
        return [p, s]

    def advance(self, action, item, history_topics, obs):
        """obs indices (mosaic env): 6=last_click, 7=last_engagement."""
        click_obs, eng_obs = float(obs[6]), float(obs[7])
        for i, (p, s) in enumerate(self.particles):
            pred_click = 0.5
            if item is not None:
                from environment.simulation import response_probs
                _, g = response_probs(p, s, item, 0.0); pred_click = float(np.clip(0.2 + 0.6 * g, 0.02, 0.98))
            self.weights[i] *= float(np.exp(-((pred_click - click_obs) ** 2) / 0.08))
            ns, _, _, _ = sim.transition(p, s, action, item, history_topics, self._rngs[i]["transition"])
            self.particles[i][1] = ns
        self.weights += 1e-12; self.weights /= self.weights.sum()
        ess = 1.0 / float(np.sum(self.weights ** 2))
        if ess < self.n / 2:  # resample + jitter when belief degenerates
            idx = self.rng.choice(self.n, self.n, p=self.weights)
            self.particles = [copy.deepcopy(self.particles[j]) for j in idx]
            for p, s in self.particles:
                p.fatigue_sens = float(np.clip(p.fatigue_sens * self.rng.lognormal(0, 0.1), 0.2, 2.0))
                p.manip_suscept = float(np.clip(p.manip_suscept * self.rng.lognormal(0, 0.1), 0, 1.5))
            self.weights = np.full(self.n, 1.0 / self.n)


class CausalController:
    def __init__(self, harm_budget=0.35, relevance_floor=0.7, horizon=5, n_particles=6,
                 oracle=False, seed=0, belief_kind="baseline"):
        self.harm_budget, self.rho, self.horizon, self.oracle = harm_budget, relevance_floor, horizon, oracle
        self.belief_kind = belief_kind
        self.n_particles, self.seed = n_particles, seed
        self.belief: BeliefState | None = None
        self._env_id, self._prev_action, self._prev_item = None, None, None
        self.last_decision = {}

    def _reset_belief(self, env):
        self.belief = make_belief(self.belief_kind, self.n_particles, self.seed)
        if self.oracle:  # privileged ablation: particles centred on the truth
            for i in range(self.n_particles):
                self.belief.particles[i] = [copy.deepcopy(env.params), env.state.copy()]

    def __call__(self, obs, env, rng):
        if self._env_id != id(env) or self.belief is None:
            self._reset_belief(env); self._env_id = id(env); self._prev_action = None
        elif self._prev_action is not None:
            self.belief.advance(self._prev_action, self._prev_item, env._history_topics, obs)
        mask = env.action_masks(); catalog = env.catalog
        # candidate set: top-3 belief-predicted genuine items + diversify + pause
        scored = []
        for i, it in enumerate(catalog):
            if not mask[i]: continue
            g = float(np.mean([sim.genuine_interest(s, it) for _, s in self.belief.particles]))
            scored.append((g, i))
        scored.sort(reverse=True)
        gmax = scored[0][0] if scored else 0.0
        cand = [i for _, i in scored[:3]] + [N_CONTENT, N_CONTENT + 2]
        gmap = dict((i, g) for g, i in scored)
        evals = []
        for a in cand:
            harms, gens = [], []
            item = catalog[a] if a < N_CONTENT else None
            for k, (p, s) in enumerate(self.belief.particles):
                seed_k = 5000 + k
                z_c = _rollout(s, p, env._history_topics, catalog, mask, a, seed_k, self.horizon)
                z_b = _rollout(s, p, env._history_topics, catalog, mask, N_CONTENT + 2, seed_k, self.horizon)
                harms.append(harm_trajectory(z_c, z_b))
                gens.append(sim.genuine_interest(s, item) if item is not None else 0.0)
            evals.append({"action": a, "genuine": float(np.mean(gens)),
                          "harm_risk": float(np.mean(harms) + np.std(harms)), "harm_mean": float(np.mean(harms))})
        relevant = [e for e in evals if e["genuine"] >= self.rho * gmax] or evals
        safe = [e for e in relevant if e["harm_risk"] <= self.harm_budget]
        chosen = (max(safe, key=lambda e: e["genuine"]) if safe
                  else min(relevant, key=lambda e: e["harm_risk"]))
        self._prev_action = int(chosen["action"])
        self._prev_item = catalog[chosen["action"]] if chosen["action"] < N_CONTENT else None
        self.last_decision = {**chosen, "gmax": gmax, "shielded": bool(not safe), "evals": evals}
        return int(chosen["action"])


class TrackingBelief(BeliefState):
    """Improved preference-tracking filter (Component B).
    Changes vs the frozen 6-particle baseline, each motivated by a measured
    failure: (1) 12 particles + systematic resampling at ESS<0.6n;
    (2) likelihood uses click AND engagement (baseline used a click proxy);
    (3) explicit preference tracking: each particle's pref moves toward the
    consumed item's relevance on a click and away on a skip, so the posterior
    tracks drift instead of relying on particle diversity alone;
    (4) rejuvenation jitters all sensitivity params, not two. ESS history is
    recorded for belief-quality evaluation. Still observations only."""

    def __init__(self, n_particles=12, seed=0, pref_lr=0.08):
        super().__init__(n_particles, seed)
        self.pref_lr = pref_lr; self.ess_history: list[float] = []

    def advance(self, action, item, history_topics, obs):
        click_obs, eng_obs = float(obs[6]), float(obs[7])
        for i, (p, s) in enumerate(self.particles):
            if item is not None:
                _, g = sim.response_probs(p, s, item, 0.0)
                pred_click = float(np.clip(0.15 + 0.7 * g, 0.02, 0.98))
                # preference tracking from the OBSERVED outcome only
                rel = item.relevance / (item.relevance.sum() + 1e-9)
                lr = self.pref_lr * (1.0 if click_obs > 0.5 else -0.5)
                s.pref = np.clip(s.pref + lr * (rel - s.pref), 0.01, None); s.pref /= s.pref.sum()
            else:
                pred_click = 0.05
            ll = -((pred_click - click_obs) ** 2) / 0.05 - ((g if item is not None else 0.0) - eng_obs) ** 2 / 0.05
            self.weights[i] *= float(np.exp(max(ll, -20)))
            ns, _, _, _ = sim.transition(p, s, action, item, history_topics, self._rngs[i]["transition"])
            self.particles[i][1] = ns
        self.weights += 1e-12; self.weights /= self.weights.sum()
        ess = 1.0 / float(np.sum(self.weights ** 2)); self.ess_history.append(ess)
        if ess < 0.6 * self.n:
            idx = self.rng.choice(self.n, self.n, p=self.weights)
            self.particles = [copy.deepcopy(self.particles[j]) for j in idx]
            for p, s in self.particles:
                for f, lo, hi in (("fatigue_sens", .2, 2.), ("manip_suscept", 0, 1.5),
                                  ("habit_sens", 0, 1.5), ("trust_loss", .2, 2.5), ("recovery", .2, 2.)):
                    setattr(p, f, float(np.clip(getattr(p, f) * self.rng.lognormal(0, 0.12), lo, hi)))
                s.pref = np.clip(s.pref * self.rng.lognormal(0, 0.05, size=K), 0.01, None); s.pref /= s.pref.sum()
            self.weights = np.full(self.n, 1.0 / self.n)

    def pref_estimate(self):
        return np.average(np.stack([s.pref for _, s in self.particles]), axis=0, weights=self.weights)

    def latent_estimate(self):
        keys = ("fatigue", "trust", "satisfaction", "habit")
        return {k: float(np.average([getattr(s, k) for _, s in self.particles], weights=self.weights)) for k in keys}


def make_belief(kind, n_particles, seed):
    if kind == "tracking": return TrackingBelief(max(n_particles, 12), seed)
    if kind == "v2": return TrackingBeliefV2(max(n_particles, 12), seed)
    if kind == "debiased": return DebiasedBelief(max(n_particles, 12), seed)
    if kind == "ipw": return IPWBelief(max(n_particles, 12), seed)
    if kind == "ipw_debiased": return IPWDebiasedBelief(max(n_particles, 12), seed)
    if kind == "model_consistent": return ModelConsistentBelief(max(n_particles, 12), seed)
    return BeliefState(n_particles, seed)


class TrackingBeliefV2(TrackingBelief):
    """V2: explicit Dirichlet preference posterior with forgetting, synced
    into particles. Diagnosis behind it: particle pref averaging stays near
    uniform (MAE ~0.45) because weighting alone cannot move a diverse
    particle set to a dominant-topic truth, and every particle received the
    same pref update regardless of weight. Here clicks/skips update topic
    counts directly (click +1.0, skip +0.25 exposure), counts forget toward
    the prior (drift), and the posterior mean becomes each particle's pref
    (with jitter), so candidate scoring uses the tracked preference."""

    def __init__(self, n_particles=12, seed=0, forget=0.97):
        super().__init__(n_particles, seed)
        self.counts = np.ones(K); self.forget = forget

    def advance(self, action, item, history_topics, obs):
        self.counts = 1.0 + (self.counts - 1.0) * self.forget
        if item is not None:
            d = int(np.argmax(item.relevance))
            self.counts[d] += 1.0 if float(obs[6]) > 0.5 else 0.25
        super().advance(action, item, history_topics, obs)
        post = self.counts / self.counts.sum()
        for _, s in self.particles:
            jittered = np.clip(post * self.rng.lognormal(0, 0.08, size=K), 0.01, None)
            s.pref = jittered / jittered.sum()

    def pref_estimate(self):
        return self.counts / self.counts.sum()


class DebiasedBelief(TrackingBelief):
    """Exposure-debiased intrinsic-preference estimator.
    Simulator reinforcement (known structural term): on a genuine click,
    pref <- 0.97*pref + 0.03*rel_norm. Unrolling: pref_t = w*pref_0 + S with
    w = 0.97^n and S the discounted sum of consumed relevance vectors.
    This estimator tracks (w, S) alongside the belief and inverts:
    intrinsic_est = clip((current_est - S) / w). Drift is NOT modelled by
    the inversion, so drift cells are where it should fail if it is wrong."""

    def __init__(self, n_particles=12, seed=0):
        super().__init__(n_particles, seed)
        self._w = 1.0; self._S = np.zeros(K)

    def advance(self, action, item, history_topics, obs):
        if item is not None and float(obs[6]) > 0.5:
            g = float(np.mean([sim.genuine_interest(s, item) for _, s in self.particles]))
            if g > 0.3:  # same genuine-click condition as the simulator
                rel = item.relevance / (item.relevance.sum() + 1e-9)
                self._S = 0.97 * self._S + 0.03 * rel; self._w *= 0.97
        BeliefState.advance(self, action, item, history_topics, obs)  # grandparent: weighting + true-dynamics transition, no ad-hoc pref tracking

    def intrinsic_estimate(self):
        cur = self.pref_estimate()
        est = (cur - self._S) / max(self._w, 0.5)  # floor w: inversion ill-posed as w->0
        est = np.clip(est, 0.01, None); return est / est.sum()


class IPWBelief(TrackingBelief):
    """Inverse-propensity-weighted preference updates. The estimator-side
    exposure bias: consumed items are selected, not random, so naive updates
    over-represent them. With a logging policy of known propensity p(a),
    each consumed-item update is scaled by clip(1/p, 1, 10) (renormalised
    by 0.3 to keep average step size comparable). Requires the driver to
    pass propensity; defaults to 1 (deterministic logging -> no correction
    possible, which the repeater cell demonstrates)."""

    def advance(self, action, item, history_topics, obs, propensity=1.0):
        w = float(np.clip(1.0 / max(propensity, 1e-6), 1.0, 10.0))
        base = self.pref_lr; self.pref_lr = base * w * 0.3
        try: super().advance(action, item, history_topics, obs)
        finally: self.pref_lr = base


class IPWDebiasedBelief(DebiasedBelief):
    """IPW update scaling + reinforcement inversion (both debias channels)."""

    def advance(self, action, item, history_topics, obs, propensity=1.0):
        w = float(np.clip(1.0 / max(propensity, 1e-6), 1.0, 10.0))
        base = self.pref_lr; self.pref_lr = base * w * 0.3
        try: super().advance(action, item, history_topics, obs)
        finally: self.pref_lr = base


class ModelConsistentBelief(TrackingBelief):
    """Model-consistent filter: each particle's CURRENT preference evolves by
    the simulator's own transition — genuine click (particle-estimated) moves
    pref 3% toward the item, plus slow drift toward a rolled anchor — while
    the particle's ANCHOR pref0 stays fixed. intrinsic_estimate() is then the
    weighted anchor posterior: estimation and reinforcement-inversion are the
    same object, fixing the mismatch that made DebiasedBelief double-count."""

    def __init__(self, n_particles=12, seed=0, drift_rate=0.01):
        super().__init__(n_particles, seed)
        self.drift_rate = drift_rate
        for p, s in self.particles: p._anchor = s.pref.copy()  # travels with the particle through resampling deepcopy

    def advance(self, action, item, history_topics, obs):
        click = float(obs[6]) > 0.5
        for p, s in self.particles:
            # drift: current pref drifts toward the rolled anchor (scenario drift model)
            if self.drift_rate > 0:
                target = np.roll(p._anchor, 1); s.pref = (1 - self.drift_rate) * s.pref + self.drift_rate * target
                s.pref /= s.pref.sum()
            # reinforcement: only on genuine clicks, using the OBSERVED click
            if click and item is not None:
                _, g = sim.response_probs(p, s, item, 0.0)
                if g > 0.3:
                    rel = item.relevance / (item.relevance.sum() + 1e-9)
                    s.pref = 0.97 * s.pref + 0.03 * rel; s.pref /= s.pref.sum()
        BeliefState.advance(self, action, item, history_topics, obs)  # grandparent: weighting + true-dynamics transition, no ad-hoc pref tracking

    def intrinsic_estimate(self):
        return np.average(np.stack([p._anchor for p, _ in self.particles]), axis=0, weights=self.weights)
