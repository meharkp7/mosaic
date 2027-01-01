# MOSAIC Phase 10 — Confirmatory Benchmark & Research Contribution Assessment

Question (pre-registered, experiments/phase10/preregistration.json): does MOSAIC
demonstrate a meaningful, reproducible engagement-wellbeing trade-off across
heterogeneous and shifted populations? RL beating the heuristic was explicitly
NOT a success criterion. Frozen Phase 9 defaults, 100 RL runs (4 modes x B1–B5 x
5 seeds, 30k steps), validation-only checkpoint selection, final checkpoints
reported alongside best. Artefacts: experiments/phase10/{phase10_results.csv,
phase10_episodes.csv, tradeoff_verdict.json, tradeoff_scatter.png, runs/*/}.

## Verdict against the pre-registered criteria
**T1 Frontier — PASS.** Every scenario has 4–6 Pareto-non-dominated policies
(engagement vs trust vs violation) spanning RL modes and baselines; no single
policy dominates. The trade-off surface is real and multi-policy, not a two-point
comparison.
**T2 Association — PASS, strongly.** At episode level (best checkpoints) genuine
engagement correlates with fatigue cost (Spearman rho 0.54–0.70) and manipulation
cost (rho 0.69–0.88) in all five scenarios, p ~ 0. Caveat recorded: part of this
association is structural (active episodes accumulate both engagement and costs);
the policy-level frontier in T1 is the complementary, non-mechanical evidence.
**T3 Heterogeneity — FAIL (partial).** Worst-group ranking differs from mean
ranking in all scenarios, but the pre-registered >=20% worst-vs-mean gap is met
only under drift (B3, 0.26); elsewhere gaps are 0.11–0.15. Heterogeneity changes
rankings, but not by the registered magnitude.
**T4 Shift — PASS.** ID->OOD trust change varies across policies by 0.05–0.10
within every scenario, i.e. shift robustness is a policy property, not a constant.
(B4/B5 id_test rows are identical by design — B5's shift is an OOD-test property.)

Final-checkpoint collapse with Phase 9 defaults: cvar 0.20 (tail 2.5 fixed the
Phase 8 100% collapse), lagrangian 0.36, ppo 0.40, adaptive 0.80 (still unsolved).
Heuristic engagement (0.78–1.21) still exceeds all RL (0.29–0.46) — reported,
and irrelevant to the registered criteria.

## What MOSAIC can claim as its research contribution
1. A reproducible benchmark in which the engagement–wellbeing trade-off is
   measurable, multi-policy, and robust across heterogeneous populations,
   preference drift, partial observability and distribution shift (T1/T2/T4).
2. A stability methodology: validation-only constraint-aware checkpoint
   selection with collapse retained as a headline metric — without it, most
   headline numbers above would have been sampled from dead policies.
3. Well-documented negative results: PPO-family underperformance vs a simple
   heuristic at 30–200k steps, non-binding constraints at naive budgets, and
   bistable recommend/pause oscillation — each with a diagnosed mechanism.

## What it cannot claim
No novel RL algorithm (adaptive does not beat Lagrangian/CVaR reliably and still
collapses); no RL superiority over non-RL baselines; no clinical interpretation
of the synthetic wellbeing proxies; T3-strength heterogeneity effects.

## Recommendation: stop algorithm iteration here
Per the bigger-picture view: freeze the codebase at Phase 10 defaults, write up
the trade-off benchmark + stability methodology + negative results as the
contribution, and treat adaptive-mode collapse and budget-binding calibration as
future-work limitations rather than another tuning loop. Any further work should
be paper-driven (literature positioning, sensitivity appendix), not knob-driven.
