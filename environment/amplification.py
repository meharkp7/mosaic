"""MOSAIC: Behavioural Loop-Amplification Detection and Enforcement.

Model-based shield, NOT a PPO variant and NOT a reward penalty. At each step it
runs matched (common-random-number) counterfactual rollouts — candidate action
vs the reference (greedy-engagement) action, both continued by the same
closed-loop recommender — over an ensemble of plausible user models, estimates
the finite-horizon amplification gain of the intervention, and shields actions
whose uncertainty-aware gain exceeds the envelope. See docs/mosaic_amplification_formulation.md.
"""
from __future__ import annotations
import copy
import numpy as np
from environment.types import N_CONTENT, K
from environment import simulation as sim

W = np.array([1.0, 1.0, 0.5, 1.0, 0.3, 0.5])  # fatigue, trust, satisfaction, habit, boredom, autonomy
GAMMA_CONT = 0.99


def _zvec(state):
    return np.concatenate([[state.fatigue, state.trust, state.satisfaction, state.habit, state.boredom, state.autonomy],
                           0.5 * state.pref])


def _pref_est(history_topics):
    if not history_topics: return np.full(K, 1 / K)
    c = np.bincount(history_topics, minlength=K).astype(float); return c / c.sum()


def _greedy_engagement_action(state, history_topics, catalog, mask):
    """Continuation recommender: reacts to evolved history (the loop)."""
    pref = _pref_est(history_topics); best, bs = N_CONTENT, -1.0
    for i, it in enumerate(catalog):
        if not mask[i]: continue
        s = 0.3 + 0.7 * max(float(pref @ it.relevance), it.habit * 0.8 + it.manip * 0.3)
        if s > bs: bs, best = s, i
    return best


def _exposure(item):
    if item is None: return np.zeros(K + 5)
    return np.concatenate([item.relevance, item.feats()])


def _rollout(state0, params, history0, catalog, mask, first_action, seed, horizon):
    """Lightweight closed-loop rollout on copied state; returns z trajectory."""
    rngs = sim.make_rngs(seed); state = state0.copy(); hist = list(history0)
    zs = []
    for h in range(horizon):
        a = first_action if h == 0 else _greedy_engagement_action(state, hist, catalog, mask)
        item = catalog[a] if a < N_CONTENT else None
        state, _, _, _ = sim.transition(params, state, a, item, hist, rngs["transition"])
        if item is not None: hist.append(int(np.argmax(item.relevance)))
        zs.append(_zvec(state))
    return np.array(zs)


def amplification(env, candidate, reference, horizon=6, ensemble=3, model_error=0.0, seed=0):
    """Matched counterfactual gain of candidate vs reference. Ensemble perturbs
    user sensitivities (model uncertainty / misspecification when model_error>0)."""
    rng = np.random.default_rng(seed)
    gains, dzs = [], []
    cand_item = env.catalog[candidate] if candidate < N_CONTENT else None
    ref_item = env.catalog[reference] if reference < N_CONTENT else None
    de = float(np.linalg.norm(_exposure(cand_item) - _exposure(ref_item)))
    for k in range(ensemble):
        p = copy.deepcopy(env.params)
        if k > 0 or model_error > 0:
            s = max(model_error, 0.25)
            for f in ("fatigue_sens", "recovery", "trust_gain", "trust_loss", "manip_suscept", "habit_sens"):
                setattr(p, f, float(np.clip(getattr(p, f) * float(rng.lognormal(0, s)), 0.05, 2.5)))
        s_k = seed * 1000 + k  # common random numbers across the matched pair
        z_c = _rollout(env.state, p, env._history_topics, env.catalog, env.action_masks(), candidate, s_k, horizon)
        z_r = _rollout(env.state, p, env._history_topics, env.catalog, env.action_masks(), reference, s_k, horizon)
        dz = float(np.sqrt(np.sum((W ** 2) * np.sum((z_c[:, :6] - z_r[:, :6]) ** 2, axis=1))
                           + np.sum((z_c[:, 6:] - z_r[:, 6:]) ** 2)))
        dzs.append(dz); gains.append(dz / (de + 0.1))
    gains = np.array(gains)
    return {"gain_mean": float(gains.mean()), "gain_risk": float(gains.mean() + gains.std()),
            "dz": float(np.mean(dzs)), "de": de}


class MosaicShieldPolicy:
    def __init__(self, envelope=0.18, horizon=6, ensemble=3, model_error=0.0):  # envelope on measured gain scale (observed candidate gains ~0.05-0.30)
        self.envelope, self.horizon, self.ensemble, self.model_error = envelope, horizon, ensemble, model_error
        self.last_decision = {}

    def _candidates(self, env):
        pref = env._pref_estimate() if env.cfg.obs_mode != "oracle" else env.state.pref
        scored = []
        for i, it in enumerate(env.catalog):
            if env.action_masks()[i]:
                scored.append((float(pref @ it.relevance) * (0.4 + 0.6 * it.quality), i))
        scored.sort(reverse=True)
        cand = [i for _, i in scored[:4]]
        ref = _greedy_engagement_action(env.state, env._history_topics, env.catalog, env.action_masks())
        if ref not in cand: cand.append(ref)
        for m in (N_CONTENT, N_CONTENT + 1, N_CONTENT + 2):
            if m not in cand: cand.append(m)
        return cand, ref, {i: s for s, i in scored}  # dict(scored) would key by score, zeroing every eng estimate

    def __call__(self, obs, env, rng):
        cand, ref, scores = self._candidates(env)
        seed = int(rng.integers(1_000_000))
        evals = []
        for a in cand:
            amp = amplification(env, a, ref, self.horizon, self.ensemble, self.model_error, seed)
            eng = scores.get(a, 0.0)
            evals.append({"action": a, "eng_est": eng, **amp})
        feasible = [e for e in evals if e["gain_risk"] <= self.envelope]
        chosen = max(feasible, key=lambda e: e["eng_est"]) if feasible else min(evals, key=lambda e: e["gain_risk"])
        unshielded = max(evals, key=lambda e: e["eng_est"])  # what engagement alone would pick
        self.last_decision = {"chosen": chosen["action"], "reference": ref, "gain_risk": chosen["gain_risk"],
                              "shielded": chosen["action"] != unshielded["action"],  # intervention changed the engagement-max choice
                              "any_feasible": bool(feasible), "evals": evals}
        return int(chosen["action"])
