# MOSAIC — Final Report (MOSAIC integration)

## Prior-art verdict (Phase 1, targeted search)
No equivalent of the full MOSAIC design was found. Closest: population/network
feedback control with stability guarantees (online feedback optimisation over
Friedkin–Johnsen dynamics; closed-loop control synthesis, 2026), induced-
preference-shift penalisation (Carroll et al. 2022, endpoint deviation penalty),
CAFL ( causal debiasing of training data), and generic safe-RL ensemble shields.
Defensible distinction, implemented as specified in docs/mosaic_amplification_formulation.md:
per-individual finite-horizon input–output gain of a single intervention,
propagated through the closed recommender loop, estimated with matched
common-random-number counterfactuals over a user-model ensemble, enforced as an
action shield (never a reward term). The small-gain statement there is a
sufficient condition under explicit Lipschitz assumptions, not a claimed
guarantee for a learned deployment policy.

## Implementation (mosaic/mosaic.py)
Candidates = top-4 genuine-interest items + greedy-engagement reference +
diversify/explore/pause. Each candidate gets matched counterfactual rollouts
(H=6, closed-loop greedy continuation, common seeds) under 3 ensemble user
models; gain risk = mean + std. Shield picks max estimated genuine engagement
with gain_risk <= envelope, else the minimum-risk candidate. Two implementation
bugs were caught by tests/smoke and fixed: an engagement-estimate dict keyed by
score (zeroed all estimates), and a shield flag that could never fire because
the reference action has zero self-gain. Runtime for the validation suite: ~59s.

## Experimental validation (20 episodes/policy, B2–B5, id seeds)
Engagement / final trust:
| policy | B2 | B3 | B4/B5 |
|---|---|---|---|
| heuristic | 0.784/0.102 | 0.788/0.100 | 0.784/0.102 |
| MOSAIC noshield (=quality-greedy) | 0.645/0.102 | 0.642/0.100 | 0.645/0.102 |
| PPO (Phase 10 best ckpt) | 0.517/0.046 | 0.411/0.118 | 0.415/0.043 |
| MOSAIC envelope 0.30 | 0.535/0.070 | 0.541/0.069 | 0.535/0.070 |
| MOSAIC envelope 0.18 | 0.400/0.021 | 0.414/0.021 | 0.400/0.021 |
| MOSAIC envelope 0.10 | 0.412/0.018 | 0.418/0.018 | 0.412/0.018 |
| MOSAIC misspecified (model_error 0.4) | 0.379/0.021 | 0.386/0.021 | 0.379/0.021 |
Shield rates: 24% at envelope 0.10, 8% at 0.18, 0% unshielded. Chosen-action
amplification falls with tighter envelopes (0.07 -> 0.01), so the estimator and
shield mechanically work. **But shielding reduces both engagement AND trust in
this simulator**: low-amplification actions are off-loop, lower-relevance items,
and MOSAIC's trust dynamics penalise irrelevance (1-G) more than loop
amplification over H=6. The unit-level falsification test passes (manipulative
habit-forming items amplify more than safe high-quality ones, dz-wise), yet the
gain axis does not align with the simulator's trust axis at the policy level.
Model misspecification degrades MOSAIC slightly (0.400 -> 0.379), not catastrophically.
B4/B5 MOSAIC rows are identical because the current controller plans on simulator
state and is therefore observation-regime-invariant — a real limitation: MOSAIC
as implemented is an oracle-model controller, and a belief-state variant is
required before partial-observability claims can be made.

## Honest verdict
MOSAIC is implemented, differentiated from the located prior art, and
experimentally falsifiable — and on current evidence it does NOT improve
wellbeing outcomes in MOSAIC. The contribution is the amplification estimator +
shield machinery and the negative alignment result, not a validated better
algorithm. Claiming success would require a gain weighting (W) aligned with
long-horizon trust damage, validated on held-out dynamics — future work, stated
as such. Phase 6–10 results and baselines are preserved untouched.

## Integration
Backend: GET /mosaic/amplification-summary serves the actual summary.json (404 with run
instruction when absent). Frontend: a MOSAIC panel in the policy-comparison card
renders engagement/trust/shield-rate from that endpoint; no mock data.
Visualisation: experiments/mosaic_amplification/trajectories.png (matched-user trust/fatigue
trajectories and per-step chosen-action gain vs envelope, from scripts/plot_mosaic_amplification.py).
Frontend production build could not be verified in this environment
(node_modules absent); the JSX change is small and syntax-checked, and the API
endpoint is TestClient-verified. Python suite: 84 tests passing.
