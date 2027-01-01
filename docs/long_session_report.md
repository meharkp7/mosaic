# MOSAIC — Long-Session Induced-Preference Report

Modelling change (explicit, scenario-scoped): ScenarioConfig gained
term_scale (default 1.0 — every existing scenario byte-identical in
behaviour; all pre-existing results unaffected). LONG scenarios use
horizon=200, term_scale=0.05. Seed namespace 13000, 8 episodes/cell,
checkpoints at 25/50/100/200 steps, tracking + debiased beliefs updated in
parallel on identical trajectories.

## Induced change becomes material — slowly, and at real cost
True induced shift (heuristic, no drift): 0.027 @25, 0.055 @50, 0.127 @100,
0.254 @~134 median steps. The repeater reaches 0.194 but its sessions die
at ~29 steps (fatigue 1.0, trust 0.0). Long sessions therefore DO create
the regime the previous stage lacked — roughly 20-40x the natural-episode
induced shift — paid for with collapsed trust (0.00 in every active-driver
long cell; pause-only farms trust to 1.00 doing nothing, again).

## But the debiased estimator now fails where it should win
Intrinsic-preference error at the final checkpoint (no drift):
heuristic — tracking **0.358**, debiased 0.405; repeater — tracking 0.924,
debiased 0.955. With drift: both ~0.46. The inversion that was exactly
right at induced=0.006 is actively harmful at induced=0.25. Mechanism:
the inversion subtracts the *simulator's* reinforcement path (S, w) from
the *filter's* current estimate, but the filter's pref does not evolve by
the simulator's reinforcement rule — TrackingBelief moves pref toward
consumed items on every click/skip outcome with its own learning rate.
Subtracting true-dynamics S from a differently-evolved estimate
double-counts part of the movement. A correct debias must invert the
estimator's own update path, or the belief must adopt the true dynamics
as its pref transition (a model-consistent filter) — the current pairing
is structurally mismatched, and this experiment proves it.

## Settled picture across the whole preference line
- Natural episodes: induced <= 0.006 — design-identifiable only (factorial).
- Long sessions: induced grows ~linearly with genuine-click count
  (0.03/step reinforcement), reaching 0.13 by 100 steps under a normal
  heuristic, at the cost of trust collapse in this dynamics regime.
- No tested estimator (tracking, Dirichlet, IPW, reinforcement-inversion)
  recovers intrinsic preferences better than ~0.36, and the inversion
  estimator is only valid when induced is negligible — where it is useless.
- The next real step, stated not attempted: a model-consistent belief
  filter whose preference transition IS the simulator's reinforcement +
  drift model, making inversion and estimation the same object.
Artefacts: experiments/long_sessions/summary.json; 103 tests passing.
