# MOSAIC — Debiased Intrinsic-Preference Estimator Report

Implementation (DebiasedBelief, new belief kind; frozen filters untouched):
tracks the simulator's known reinforcement recurrence — on a genuine click,
pref <- 0.97*pref + 0.03*rel — by maintaining w = 0.97^n and the discounted
consumed-relevance sum S, then inverting intrinsic = clip((current - S)/w).
Drift is deliberately not modelled, making drift cells its falsification test.

## Results (error vs intrinsic pref0; tracking current-estimate in brackets)
| cell | true induced shift | tracking | debiased |
|---|---|---|---|
| natural, no drift | 0.006 | 0.426 | **0.420** |
| natural, drift | 0.126 | 0.426 | **0.420** |
| diagnostic forced-96, no drift | 0.015 | 0.482 | **0.478** |
| diagnostic forced-96, drift | 0.410 | 0.490 | 0.494 |

## Verdict
The inversion is mathematically correct and practically irrelevant in this
simulator. In natural cells it recovers almost exactly the induced component
(0.426 -> 0.420 against a true induced shift of 0.006) — the mechanism works,
and its ceiling is the induced magnitude itself. That ceiling stays low even
under forced 96-step exposure (induced 0.015), because genuine clicks are
rare once fatigue suppresses clicking, so the reinforcement channel seldom
fires. Under drift the debiaser correctly fails to help (0.494 vs 0.490):
drift is not in its model, and it does not hallucinate a correction there.

The residual intrinsic error (~0.42) is therefore NOT exposure-induced
preference change. It is ordinary identification error — the filter's
estimate is built from consumed items (exposure bias in the *estimator*,
not the user). Inverting user-side reinforcement cannot fix estimator-side
exposure bias. The two were conflated in the motivating question; this
experiment separates them, and the answer is that the estimator, not the
user dynamics, is where the 0.42 lives.

Recommendation: do not pursue intrinsic-preference controllers in MOSAIC
until (a) the estimator's exposure bias is addressed directly (e.g.
inverse-propensity weighting of consumed-item updates using known logging
policy propensities), and (b) a regime exists where induced shift is
material relative to identification error. Both are stated, neither attempted.
Artefacts: experiments/debiased/summary.json; 100 tests passing.
