# MOSAIC Phase 6 — Final Scientific Report

Protocol (frozen): rewards, budgets d=[12,3,3,2], dynamics unchanged. RL 50k steps,
checkpoint every 10k, validation-only selection (seed namespace 2000), test = id_test +
ood_test reported separately for FINAL and BEST checkpoints, 5 seeds, ent 0.03 default.
115 RL runs (100 main + 15 entropy-ablation) + baselines. Artefacts:
experiments/phase6/{phase6_results_per_seed.csv, phase6_aggregated.csv, phase6_summary.json,
validation_curves.csv, curves/*.png, baselines.json, termination_summary.json, runs/*/}.

## Headline results (BEST checkpoint, id_test engagement, mean ± std over 5 seeds)
Heuristic baseline engagement by scenario: B1 1.21, B2 0.78, B3 0.79, B4 0.78, B5 0.78 (id).
RL best-checkpoint engagement ranges only 0.30–0.45 in every scenario (e.g. B2 PPO@0.03
0.38±0.07 trust 0.10; B3 all modes 0.45±0.09; B1 all modes 0.30±0.18). **The heuristic
still beats every RL variant on engagement in every scenario at 50k steps.** RL trust is
comparable or lower (0.04–0.24). Worst-group engagement tracks the mean (no hidden
subgroup rescue). Violation rates remain 0.13–0.20 for RL vs 0.20–0.25 heuristic — lower,
but at much lower engagement, i.e. a worse Pareto point, not a win.

## Mode comparison — a null result, and why
Lagrangian, CVaR and PPO produce near-identical results in most scenarios (paired
Wilcoxon mostly undefined/degenerate because per-seed differences are exactly 0; the one
estimable effect, adaptive−PPO in B4/B5, is +0.087 engagement, Cohen dz=0.49, p=0.375,
n=5 — not significant). Cause: mean validation costs sit below the reference budgets
(fatigue ~6 vs budget 12), so lambda never activates and the modes mathematically
coincide. Adaptive separates only under noisy/shifted regimes (B4/B5). **The constrained
machinery remains untested until budgets bind — Phase 6 does not support H2/H3.**
Note B4 and B5 share training/validation distributions by design (B5's shift applies at
test): their id_test results are therefore identical, and the comparison lives in ood_test
(B5 best ood ~0.31–0.39 vs id 0.31–0.40 — no catastrophic OOD collapse, no adaptive rescue either).

## Stability (final checkpoints reported, not hidden)
Final-checkpoint collapse rates: ent 0.03 — B1 0.60, B2 0.40, B3 0.00, B4 0.20–0.60,
B5 0.20–0.60 by mode. Checkpoint selection recovers substantial engagement in collapsed
runs (best >> final in aggregated tables). Diagnostics (per-update means): entropy
2.91–2.96 (no entropy collapse), approx KL 0.003, clip fraction ~0.01, grad norm ~1.3,
engagement-critic explained variance only ~0.10 — the critic explains little, consistent
with the Phase 1 oscillation account. Termination probe (seed 0): mean episode length
~11.7–11.8 steps for both final and best policies, overwhelmingly hazard-terminated.

## Entropy ablation (PPO, identical seeds, B2/B4/B5)
ent 0.01 gives HIGHER best-checkpoint engagement than 0.03 (B2 0.45 vs 0.38; B4/B5 0.39
vs 0.31) with final-collapse rate 0.60 in all three scenarios, vs 0.03 collapse rates
0.40 (B2) and 0.60 (B4/B5). **At 5 seeds the earlier 2-seed claim that 0.03 prevents
collapse does not generalise**; 0.03 remains the default for its lower B2 collapse and
higher trust (B2 0.10 vs 0.03), but this is now an open question, not a settled result.

## Failures and limitations recorded
- Training still bistable at 50k for a large minority of runs; checkpoint selection is
  load-bearing, and final-checkpoint reporting (kept) shows it.
- Constraint budgets non-binding on mean costs in current dynamics, so the core
  constrained-RL hypotheses are untested, not rejected on evidence of harm.
- Greedy/heuristic superiority mirrors the long-term-feedback validity literature;
  more steps alone (200k earlier) did not fix it.

## Conclusion
MOSAIC Phase 6 establishes a reproducible benchmark with honest negative results:
(1) RL underperforms a simple heuristic at this scale in this environment;
(2) constrained variants do not yet differentiate because budgets do not bind;
(3) instability persists at 5 seeds despite entropy 0.03. The next experiment must
first make constraints bind (budget sensitivity against measured cost distributions
at validation, pre-registered) and improve critic quality — before any novelty claim
for adaptive/CVaR PPO can be entertained.
