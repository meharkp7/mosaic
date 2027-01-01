# MOSAIC — Mathematical Formulation (v1, frozen for M1–M3)

POMDP `E=(S,A,O,T,Z,R,C,gamma)`, gamma=0.99. Topics K=6, catalogue N=24,
actions A={recommend_i (24), diversify, explore, pause} with scenario mask.

**User** `theta_u ~ P_phi(theta)`: pref0~Dirichlet (one dominant topic),
fatigue_sens alpha_u, recovery beta_u, trust_gain< trust_loss (asymmetric),
manip_suscept & habit_sens correlated via latent vulnerability~Beta(2,3).
OOD (B5) shifts P_phi (shift=1.0). Simulator-only; hidden unless oracle.

**Content** `x_i=(r_i,e_i,n_i,m_i,a_i,q_i)`; manip m and habit a independent
by construction; quality q negatively loaded on m.

**Genuine interest** `G=(p_t . r_i)(0.4+0.6 q_i)` — manip/habit cannot create G.
Click: `logit=-1.2+2.2G+0.8 novelty-match+1.0 habit-pull+0.7 m*suscept-1.2F-0.8 rep`,
raw engagement uses habit, genuine reward does not. This separation is the core construct.

**Transitions** (all clip[0,1], user-parameterised, eps~N(0,0.005)):
F' = F + alpha_u(0.05+0.10a+0.05 eng) [pause: -0.18 beta_u]; trust asymmetric
gain `0.04*G*q*trust_gain` vs loss `trust_loss(0.18 m*suscept+0.05(1-G))`;
satisfaction tracks G dragged by F and repetition; habit per-topic from
repeated habit-forming exposure (decay 0.98); preferences drift (B3 gradual
rate 0.01, abrupt roll at step 25) and reinforce on genuine clicks.
Termination: hazard = term_base + fatigue/trust/satisfaction distress terms.

**Objectives (never collapsed):** R=[genuine_eng, satisfaction, trust, diversity, autonomy],
C=[fatigue_burden, manip_exposure, habit_proxy, trust_degradation].
Budgets d=[12,3,3,2] per episode, calibrated from measured baseline cost means (assumption A3, sensitivity sweep pending).

**Optimisation:** max J_E s.t. J_Cj<=d_j. Lagrangian lambda_j<-[lambda_j+0.05(J_Cj-d_j)]+,
separate cost critics V_C=[VF,VM,VH,VL], GAE per cost. CVaR mode replaces mean
with CVaR_0.8 of episode costs. Adaptive mode: d_eff=d(1-0.5*u), u in {0,.5,1}
by observation regime (uncertainty estimator v1 — hypothesis, not established).
Proxies are modelled constructs, NOT clinical measures (see limitations in README).
