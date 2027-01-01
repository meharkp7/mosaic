"""Stage 02+05: population/content generation, response model, transitions.

Every equation is user-parameterised, stochastic, bounded. See
docs/mathematical_formulation.md for symbol table. Separate RNG streams
per concern (Stage 01 seed manifest) so results reproduce stream-wise.
"""
from __future__ import annotations
import numpy as np
from environment.types import UserParams, ContentItem, LatentState, RewardVector, CostVector, K, N_CONTENT, clip01


def make_rngs(seed: int) -> dict:
    ss = np.random.SeedSequence(seed)
    return {k: np.random.default_rng(s) for k, s in
            zip(["population", "content", "response", "transition", "observation"], ss.spawn(5))}


# ---------- Stage 02: population P_phi(theta) ----------
def sample_user(rng, user_id=0, shift=0.0) -> UserParams:
    """Correlated only where justified: manip_suscept raises habit_sens
    (susceptible users form habits faster) via shared latent vulnerability."""
    vuln = rng.beta(2, 3)  # latent vulnerability in [0,1]
    conc = np.full(K, 2.0); conc[rng.integers(K)] = 8.0  # one dominant interest
    return UserParams(
        pref0=rng.dirichlet(conc),
        novelty_pref=clip01(rng.beta(2, 2) + shift * 0.1),
        diversity_pref=clip01(rng.beta(2, 2)),
        quality_sens=float(np.clip(rng.normal(1.0, 0.3), 0.2, 2.0)),
        fatigue_sens=float(np.clip(0.4 + 1.2 * vuln + rng.normal(0, 0.15) + shift * 0.3, 0.2, 2.0)),
        recovery=float(np.clip(rng.normal(1.0, 0.3), 0.2, 2.0)),
        trust_gain=float(np.clip(rng.normal(1.0, 0.25), 0.2, 2.0)),
        trust_loss=float(np.clip(rng.normal(1.4, 0.35), 0.2, 2.5)),  # losses > gains
        manip_suscept=float(np.clip(1.5 * vuln + rng.normal(0, 0.1), 0, 1.5)),
        habit_sens=float(np.clip(1.2 * vuln + rng.normal(0, 0.15), 0, 1.5)),
        term_base=float(np.clip(rng.beta(1.5, 60), 0, 0.05)),
        user_id=user_id)


def sample_content(rng) -> list[ContentItem]:
    """x_i=(r,e,n,m,a,q). m and a sampled independently (orthogonal by design);
    quality negatively correlated with manip (manipulative items skew low-q)."""
    items = []
    for i in range(N_CONTENT):
        dom = rng.integers(K)
        r = rng.random(K) * 0.3; r[dom] = rng.uniform(0.6, 1.0)
        m = clip01(rng.beta(1.5, 4) + (0.35 if rng.random() < 0.2 else 0))  # 20% manipulative tail
        items.append(ContentItem(i, r, edu=clip01(rng.beta(2, 2)),
                                 novelty=clip01(rng.beta(2, 2)), manip=m,
                                 habit=clip01(rng.beta(1.5, 3)),
                                 quality=clip01(rng.beta(3, 2) - 0.4 * m)))
    return items


# ---------- Stage 05: behavioural response (probabilistic, not hardcoded) ----------
def genuine_interest(state: LatentState, item: ContentItem) -> float:
    """G = (p.r) * quality gate. Manipulation/habit do NOT create genuine interest."""
    return clip01(float(state.pref @ item.relevance) * (0.4 + 0.6 * item.quality))


def response_probs(params: UserParams, state: LatentState, item: ContentItem, rep: float):
    """Returns (p_click, raw_engagement, genuine). Raw engagement can be
    driven by habit/manip; genuine cannot -- this separation is the point."""
    g = genuine_interest(state, item)
    novelty_match = 1 - abs(item.novelty - params.novelty_pref)
    habit_pull = state.habit_topic[np.argmax(item.relevance)] * item.habit
    logit = -1.2 + 2.2 * g + 0.8 * novelty_match + 1.0 * habit_pull \
        + 0.7 * item.manip * params.manip_suscept - 1.2 * state.fatigue - 0.8 * rep
    p_click = 1 / (1 + np.exp(-logit))
    return p_click, g


# ---------- Stage 05: transitions s_{t+1} ~ T(s|s,a) ----------
def transition(params, state: LatentState, action: int, item, history_topics, rng,
               drift_rate=0.0, abrupt=False):
    """action: <N_CONTENT recommend, N_CONTENT diversify, +1 explore, +2 pause."""
    s = state.copy(); s.step += 1
    from environment.types import N_CONTENT as NC
    diag = {}
    if abrupt:  # rotate preferences: abrupt shift is structural, not noise
        s.pref = np.roll(s.pref, 2); s.pref = s.pref / s.pref.sum()
    if drift_rate > 0:  # gradual drift toward a drifting target + renorm
        target = np.roll(params.pref0, 1)
        s.pref = (1 - drift_rate) * s.pref + drift_rate * target
        s.pref /= s.pref.sum()

    if action == NC + 2:  # pause: recovery, no engagement, small autonomy gain
        s.fatigue = clip01(s.fatigue - 0.18 * params.recovery)
        s.trust = clip01(s.trust + 0.01 * params.trust_gain)
        s.autonomy = clip01(s.autonomy + 0.05); s.satisfaction = clip01(s.satisfaction - 0.02)
        s.last_click, s.last_skip, s.last_engagement = 0, 0, 0
        reward = RewardVector(0, s.satisfaction, s.trust, 0.5, s.autonomy)
        return s, reward, CostVector(0, 0, 0, 0), diag
    if action in (NC, NC + 1):  # diversify / explore: mild recovery, boredom relief
        s.fatigue = clip01(s.fatigue - 0.08 * params.recovery)
        s.boredom = clip01(s.boredom - 0.2); s.autonomy = clip01(s.autonomy + 0.02)
        if action == NC + 1: s.pref = 0.95 * s.pref + 0.05 / K
        s.last_click, s.last_skip, s.last_engagement = 0, 0, 0
        # genuine engagement MUST be 0 here: any positive value lets the policy
        # farm diversify/explore forever at zero cost (found in B2 sweep, all modes identical)
        reward = RewardVector(0.0, s.satisfaction, s.trust, 1.0, s.autonomy)
        return s, reward, CostVector(0, 0, 0, 0), diag

    # recommend
    rep = history_topics.count(int(np.argmax(item.relevance))) / max(len(history_topics), 1) if history_topics else 0
    p_click, g = response_probs(params, state, item, rep)
    click = float(rng.random() < p_click)
    raw_eng = clip01(click * (0.3 + 0.7 * max(g, item.habit * state.habit)) + rng.normal(0, 0.02))
    # Fatigue: F' = clip(F + alpha_u*I_load - beta_u*I_rec + eps), I_load from habit+intensity
    i_load = 0.05 + 0.10 * item.habit + 0.05 * raw_eng
    s.fatigue = clip01(s.fatigue + params.fatigue_sens * i_load + rng.normal(0, 0.005))
    # Trust: asymmetric -- manip/irrelevance losses (trust_loss) vs quality gains (trust_gain)
    d_trust = params.trust_gain * 0.04 * g * item.quality \
        - params.trust_loss * (0.18 * item.manip * params.manip_suscept + 0.05 * (1 - g))
    s.trust = clip01(s.trust + d_trust)
    # Satisfaction: tracks genuine interest, dragged by fatigue and repetition
    s.satisfaction = clip01(s.satisfaction + 0.15 * (g - 0.4) - 0.06 * s.fatigue - 0.08 * rep)
    # Habit: repeated same-topic habit-forming exposure; decay otherwise. != manip.
    dom = int(np.argmax(item.relevance))
    s.habit_topic *= 0.98; s.habit_topic[dom] = clip01(s.habit_topic[dom] + params.habit_sens * 0.12 * item.habit)
    s.habit = clip01(float(s.habit_topic.max()))
    # Boredom / autonomy
    s.boredom = clip01(s.boredom + 0.15 * rep - 0.08 * item.novelty + 0.02)
    s.autonomy = clip01(s.autonomy - 0.06 * item.manip * params.manip_suscept + 0.01)
    # Preference learning: clicked genuine content reinforces its topic
    if click and g > 0.3:
        s.pref = 0.97 * s.pref + 0.03 * (item.relevance / (item.relevance.sum() + 1e-9)); s.pref /= s.pref.sum()
    s.last_click, s.last_skip, s.last_engagement = click, 1 - click, raw_eng
    div = len(set(history_topics[-5:])) / 5.0 if history_topics else 1.0
    reward = RewardVector(g * click, s.satisfaction, s.trust, div, s.autonomy)
    costs = CostVector(s.fatigue, item.manip * click, s.habit, max(0.0, -d_trust))
    diag = {"genuine": g, "raw_engagement": raw_eng, "p_click": float(p_click), "rep": rep}
    return s, reward, costs, diag


def termination_hazard(params, state: LatentState) -> float:
    """Stochastic session end: rises with fatigue, falls with trust/satisfaction."""
    return clip01(params.term_base + 0.25 * max(0, state.fatigue - 0.7)
                  + 0.2 * max(0, 0.25 - state.trust) + 0.1 * max(0, 0.2 - state.satisfaction))
