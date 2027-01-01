# MOSAIC — Unified Controller Overnight Report

Checkpoint before changes: 88 tests passing, Phase 6–10 + causal artefacts
preserved. After: **94 tests passing**, frontend production build **passes**
(`npm ci --cache ./.npm-cache` then `vite build`, dist built in 583ms; the
default npm cache dir is not writable in this environment, hence the flag).
Endpoints verified 200: /health, /policies, /mosaic/amplification-summary,
/mosaic/causal-summary, /mosaic/research-summary (new, serves
experiments/unified/summary.json). Frontend gained a research dashboard
(scenario-switchable policy table, frozen budgets, belief quality) fed only
by that endpoint. No historical results overwritten.

## What was built
**TrackingBelief** (mosaic/causal_controller.py): 12 particles, click+engagement
likelihood, ESS-monitored systematic resampling (ESS history recorded),
rejuvenation of all sensitivities, and explicit preference tracking from
observed clicks/skips. The 6-particle BeliefState is untouched as comparator.
**UnifiedController** (mosaic/unified_controller.py): per-dimension harm
(fatigue/trust/habit/satisfaction) from matched counterfactuals checked against
remaining episodic budgets; consumption books only the chosen action's
first-step predicted harm (no forecast double-counting); logged fallback
(min normalized excess among relevant candidates; controlled diversification
when nothing is relevant); session reset per episode. Budgets frozen from
validation seeds 2000 medians: fatigue 2.44, trust 0.73, habit 0.06,
satisfaction 0.12 (experiments/unified/calibration.json).

## Direct answers
1. **Did episodic budgeting reduce cumulative fatigue? No.** Unified final
   fatigue 0.76–0.82 vs existing causal 0.73 and heuristic 0.43. The safe set
   is empty ~90% of decisions (consumed + horizon forecast vs remaining binds
   almost always), so the min-excess fallback — still a recommending rule —
   dominates. Habit did fall (episodic-only 0.086–0.089 vs existing 0.145),
   so the per-dimension mechanism works where the budget is tightest.
2. **Trust/engagement protected? Engagement yes, trust no.** Unified
   engagement 0.67–0.78 vs existing causal 0.57 (paired B2 diff +0.145,
   CI [-0.08, 0.40] — not significant), trust 0.04–0.06 vs heuristic 0.10.
3. **Did improved belief improve policy outcomes? Yes for engagement, mixed
   for inference metrics.** Belief-only (tracking, no episodic budget)
   reaches 0.76–0.83 engagement vs 0.57 existing — the largest single gain in
   this cycle — while measured preference error did not improve on B2
   (0.567 vs 0.498; better on B4) and predictive log-likelihood barely moved
   (-0.58 vs -0.59). The filter helps action ranking more than parameter
   recovery; oracle belief (1.0+) remains the ceiling.
4. **Did the unified controller outperform its components? No.** Belief-only
   beats unified on engagement; episodic-only matches unified on habit with
   similar engagement. The combination is not additive at the frozen budgets.
5. **Partial observability / shift?** B4/B5 results are near-identical to B2
   (the belief operates on the same observable signals; B5's shift is an OOD
   property). No robustness advantage demonstrated.
6. **Pause/irrelevance failures avoided? Yes.** Pause fraction 0.00 for
   unified; the no-floor diagnostic reproduces the all-pause collapse
   (pause 0.97, engagement 0.03), confirming the 70% floor is load-bearing.
7. **Statistically supported:** episodic-only's engagement gain over existing
   causal (paired CI just excludes 0 on B2), oracle-belief superiority,
   no-floor collapse. Unified's gains, belief-quality differences, and all
   fatigue/trust claims are NOT significant at n=20.
8. **Unresolved:** episodic fatigue control (needs an allocation/pacing
   mechanism — a first-step-check variant cut fallbacks 0.94->0.64 on
   VALIDATION with higher engagement but equal fatigue, exploratory only,
   not test-confirmed); belief preference recovery; adaptive-mode collapse
   from earlier phases.

Iteration note: the first-step budget-check variant was implemented and
regression-tested after diagnosing fallback dominance, evaluated only on
validation seeds, and deliberately NOT promoted into the confirmatory
results. Artefacts: experiments/unified/{calibration.json, belief_quality.json,
summary.json, tradeoff.png}; reproduce with `python scripts/run_unified.py 20`.
