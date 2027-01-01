# MOSAIC — Causal Belief-Aware Feedback Controller (research stage report)

Question: can a causal, belief-aware controller reduce genuinely harmful
long-term behavioural changes without sacrificing trust through irrelevant
recommendations? Answer on current evidence: **partially — habit formation yes,
fatigue/trust no, and belief quality is the binding constraint.**

## Design (mosaic/causal_controller.py)
Belief: 6 particles over (user parameters, latent wellbeing), sampled from the
population prior, advanced by the real action, weighted by click-prediction
error against observations, resampled with jitter on degeneracy. No simulator
state is read (oracle variant exists only as a privileged ablation).
Causal harm: matched-seed counterfactual rollouts (H=5, closed-loop
continuation) of candidate vs a neutral pause trajectory per particle; harm
counts only detrimental directions (fatigue/habit up, trust/satisfaction down)
summed over the horizon; risk = mean + std across particles.
Trust protection: candidates must reach 0.7 x the best belief-predicted
genuine interest before harm is considered. Among relevant candidates, pick
max genuine interest with harm_risk <= budget; else min-harm relevant candidate.

## Protocol and calibration
Initial budgets (0.35) were on the wrong scale: predicted harm of the best
candidate has median 1.45 on VALIDATION seeds (2000), so the safe set was empty
97% of the time. Budget 1.23 (40th validation percentile) was frozen before the
final test-seed run (experiments/causal_controller/summary.json records this).
Ablations: no_floor (rho=0), no_harm (budget inf), tight (0.12), oracle belief.

## Results (20 episodes/policy, test seeds, B2 shown; B3–B5 near-identical)
| policy | engagement | trust final | fatigue final | habit final | shield |
|---|---|---|---|---|---|
| heuristic | 0.784 | 0.102 | 0.432 | 0.228 | — |
| causal calibrated (1.23) | 0.573 | 0.061 | 0.736 | 0.145 | 0.64 |
| causal full (0.35, miscalibrated) | 0.551 | 0.062 | 0.727 | 0.113 | 0.97 (fallback) |
| causal no-harm | 0.754 | 0.066 | 0.800 | 0.183 | 0 |
| causal no-floor | 0.000 | 0.750 | 0.000 | 0.050 | (pause collapse) |
| causal oracle belief | 1.021 | 0.090 | 0.778 | 0.194 | 0.97 |
| MOSAIC amplification shield | 0.400 | 0.021 | 0.830 | 0.264 | — |

## Interpretation
1. The relevance floor is necessary and works as designed: without it the
   controller collapses to pause (the previous failure); with it, safety is
   never bought purely with irrelevance.
2. Harm-directional causal control reduces the targeted long-term change it
   can see: habit final 0.145 (calibrated) vs 0.183 (no-harm), 0.228
   (heuristic), 0.264 (amplification shield).
3. It does NOT reduce fatigue (0.74 vs heuristic 0.43): per-step causal harm
   vs pause still licences continuous recommending, and episodes run until
   fatigue termination. A horizon-5, per-decision budget does not bound
   cumulative session load — an episodic harm budget is the missing piece.
4. Belief quality binds everything: oracle particles score 1.02 engagement vs
   0.55–0.58 for the learned belief. Improving the filter (better weighting,
   preference-state tracking) is worth more than more harm tuning.
5. Trust is still not protected in absolute terms (0.06 vs heuristic 0.10):
   relevance floor prevents the worst failure (previous shield: 0.02) but
   does not make the controller trust-optimal.

Integration: GET /mosaic/causal-summary + frontend panel (actual data only).
Tests: 88 passing, including harm-directionality, floor behaviour, and
belief-weight validity. Next step if pursued: episodic (session-level) causal
harm budgeting plus a learned preference-tracking belief filter, evaluated
against this stage as the frozen comparator.
