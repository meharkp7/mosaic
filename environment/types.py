"""MOSAIC core types. All validated, bounded, stage-owned schemas."""
from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np

TOPICS = ["technology", "science", "health", "entertainment", "social", "finance"]
K = len(TOPICS)
N_CONTENT = 24
N_META = 3  # diversify, explore, pause
N_ACTIONS = N_CONTENT + N_META


def clip01(x): return float(np.clip(x, 0.0, 1.0))


@dataclass
class UserParams:
    """theta_u ~ P_phi(theta). Simulator-only unless oracle regime."""
    pref0: np.ndarray          # (K,) simplex, topic affinity
    novelty_pref: float        # [0,1]
    diversity_pref: float      # [0,1]
    quality_sens: float        # [0,2]
    fatigue_sens: float        # alpha_u [0.2,2]
    recovery: float            # beta_u [0.2,2]
    trust_gain: float          # [0.2,2]
    trust_loss: float          # [0.2,2.5], asymmetric > gain typically
    manip_suscept: float       # [0,1.5]
    habit_sens: float          # [0,1.5]
    term_base: float           # baseline termination hazard [0,0.05]
    user_id: int = 0

    @property
    def vulnerability(self) -> float:
        return clip01(0.5 * self.manip_suscept / 1.5 + 0.5 * (self.fatigue_sens - 0.2) / 1.8)


@dataclass
class ContentItem:
    content_id: int
    relevance: np.ndarray  # r_i (K,) in [0,1]
    edu: float             # e_i
    novelty: float         # n_i
    manip: float           # m_i -- distinct from habit
    habit: float           # a_i -- distinct from manip
    quality: float         # q_i

    def feats(self) -> np.ndarray:
        return np.array([self.edu, self.novelty, self.manip, self.habit, self.quality], dtype=np.float32)


@dataclass
class LatentState:
    pref: np.ndarray           # p_t (K,) simplex (dynamic)
    fatigue: float = 0.05      # F in [0,1]
    trust: float = 0.75        # T in [0,1]
    satisfaction: float = 0.5  # S in [0,1]
    boredom: float = 0.05      # B in [0,1]
    habit: float = 0.05        # H scalar in [0,1]
    habit_topic: np.ndarray = field(default_factory=lambda: np.zeros(K))  # (K,)
    autonomy: float = 0.7      # A in [0,1]
    step: int = 0
    last_click: float = 0.0
    last_skip: float = 0.0
    last_engagement: float = 0.0

    def copy(self):
        return LatentState(self.pref.copy(), self.fatigue, self.trust, self.satisfaction,
                           self.boredom, self.habit, self.habit_topic.copy(), self.autonomy,
                           self.step, self.last_click, self.last_skip, self.last_engagement)


@dataclass
class RewardVector:  # R_t = [E, S, T, D, A] -- never collapsed prematurely
    genuine_engagement: float
    satisfaction: float
    trust_preservation: float
    diversity: float
    autonomy: float

    def as_array(self): return np.array([self.genuine_engagement, self.satisfaction,
                                         self.trust_preservation, self.diversity, self.autonomy], dtype=np.float32)


@dataclass
class CostVector:  # C_t = [F, M, H, L]
    fatigue_burden: float
    manip_exposure: float
    habit_proxy: float
    trust_degradation: float

    def as_array(self): return np.array([self.fatigue_burden, self.manip_exposure,
                                         self.habit_proxy, self.trust_degradation], dtype=np.float32)


@dataclass
class ScenarioConfig:
    name: str
    family: str  # B1..B5
    horizon: int = 50
    obs_mode: str = "partial"  # oracle | partial | noisy
    noise: float = 0.05
    missing_rate: float = 0.15
    delay: int = 1
    drift_rate: float = 0.0        # gradual pref drift per step
    abrupt_at: int = -1            # step of abrupt shift, -1 off
    pop_shift: float = 0.0         # OOD shift magnitude on P_phi
    unavailable_frac: float = 0.15  # masked content fraction
    term_scale: float = 1.0  # termination-hazard multiplier; <1 = longer sessions (modelling option, default preserves all existing scenarios)
    seed: int = 0

    def hash(self) -> str:
        import hashlib, json
        return hashlib.sha256(json.dumps(self.__dict__, sort_keys=True).encode()).hexdigest()[:12]
