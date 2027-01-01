# MOSAIC — Causal Preference Identification Report

Question: can a recommender identify what a user prefers independently of
what the recommender has caused the user to prefer? Short answer: **the
simulator can distinguish the two in ground truth; the observation-driven
estimator cannot recover the intrinsic component, and exposure makes its
intrinsic estimate worse than doing nothing.** Seed namespace 9000, natural
episodes only, frozen filters/comparators. Artefacts:
experiments/causal_identification/summary.json.

## Factorial (drift x exposure, matched users, 10 eps/cell)
Intrinsic preferences = params.pref0; induced change = click reinforcement
in the dynamics; drift = exogenous preference dynamics.
- No drift, pause-only: preferences move 0.000 from origin (clean null).
- No drift, heuristic exposure: preferences move only **0.006**; matched
  induced shift (recommend vs pause) = **0.006**. At natural episode lengths
  (~15–19 steps, few genuine clicks at 3% reinforcement each), the
  recommendation-induced component is nearly negligible in this simulator.
- Drift, pause-only: preferences move **0.241** (pure exogenous drift).
- Drift, heuristic: matched recommend-vs-pause difference = 0.189 — an
  interaction of exposure with drift dynamics, not a pure induced effect.
So the causal decomposition is identifiable in ground truth and the answer
is quantitative: **drift >> induced change at natural horizons.** Claims
about recommenders "creating" preferences in MOSAIC must be scoped to
longer horizons or stronger reinforcement than natural episodes provide.

## Estimator recovery: exposure biases intrinsic estimates
Belief (tracking) error vs intrinsic pref0: pause/no-info **0.322** (this is
just prior error), heuristic exposure **0.426** — exposure makes intrinsic
recovery *worse than the prior*, because the filter follows consumed items
(exposure bias) even though the true induced shift is only 0.006. Error vs
current latent preference is similar (0.42 no-drift; 0.37 under drift), i.e.
the filter estimates a consumption-weighted preference, not the intrinsic
one and not cleanly the current one. Distinguishing intrinsic from induced
preference from a single observed trajectory is therefore NOT possible with
these filters; it requires the matched-counterfactual structure itself
(pause/recommend factorial arms), which is an experimental design, not an
estimator.

## EIG probing (model-based, dominant-topic posterior)
EIG = entropy reduction of the dominant-topic posterior under the response
model's click predictions, relevance floor 0.7 retained.
Intrinsic error: EIG 0.431 vs passive 0.426 vs frozen disagreement probing
0.420 vs exploitative 0.479 (B2; B3 similar). Current-pref error: EIG 0.431
vs passive 0.420. Engagement: EIG **0.73** vs 0.89–0.95 for the others;
fatigue ~0.96 for all active policies. **EIG does not recover the
identifiable components better, and it pays engagement for it.** The
dominant-topic posterior is too coarse (and the underlying particles too
weak, per the identifiability study) for outcome-entropy to target the
right experiments.

## Conclusion
Within MOSAIC as built: (1) intrinsic vs induced preference change is
distinguishable experimentally (factorial + matched counterfactuals) and
induced change is small at natural horizons; (2) neither passive tracking,
disagreement probing, nor model-based EIG recovers intrinsic preferences
from observations — exposure bias dominates the tiny induced signal;
(3) therefore MOSAIC should make causal-preference claims only at the
experimental-design level, not as a controller capability. A controller
that targets intrinsic preferences would need an estimator explicitly
debiasing exposure (e.g. modelling the reinforcement term and inverting
it) — a concrete, falsifiable next step, not attempted here.
