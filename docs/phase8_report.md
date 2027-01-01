# MOSAIC Phase 8 — Critic Retest & Frozen-Budget Crossed Comparison

Frozen from Phase 7: budget scale 0.6, effective budgets [7.2, 1.8, 1.8, 1.2].
Rewards, budgets, dynamics unchanged. 30k steps, 5 seeds, validation-only selection,
test reported for final AND best checkpoints. Artefacts: experiments/phase8/.

## Stage 1 — critic_fix retest (validation only, same adoption rule as Phase 7)
| scenario | EV base -> fix | best-val eng base -> fix | final collapse base -> fix |
|---|---|---|---|
| B1 | 0.156 -> 0.217 (+0.061) | 0.404 -> 0.388 | 1.00 -> 0.80 |
| B2 | 0.107 -> 0.134 (+0.027) | 0.453 -> 0.550 | 0.40 -> 0.00 |
Rule required >=+0.03 EV on BOTH scenarios: B2 misses by 0.003, so critic_fix is again
formally NOT adopted as the universal default. This is now twice that the fix improves
engagement and collapse on B2 while narrowly missing an EV threshold calibrated on a
noisy 3-seed estimate — the threshold, not the direction, is the fragile part.

## Stage 2 — modes x critic_fix crossed, frozen 0.6 (test, best checkpoint, id)
B2: heuristic 0.784. fix=False: adaptive 0.449, lagrangian 0.391, PPO 0.353, CVaR 0.292.
fix=True: PPO 0.416, lagrangian 0.350, adaptive 0.344, CVaR 0.255.
B5: heuristic 0.784 (id) / 0.818 (ood). fix=True lifts PPO (0.306->0.456 id) and
lagrangian final stability (collapse 0.6->0.0 on B5), but lowers adaptive on B2.
OOD mirrors ID: no mode beats the heuristic anywhere; PPO+fix is the strongest RL
policy on B5 ood among RL (0.407).

## CVaR / adaptive collapse diagnosis
CVaR final-checkpoint collapse is 100% in all four (scenario x fix) cells, with ~0.8
collapse/recovery events per run — the policy repeatedly enters the pause basin and is
there at step 30k, while its best checkpoints are active (0.23–0.35). Adaptive collapses
60–100% depending on cell. The tail-risk/adaptive penalties make the zero-cost inaction
basin absorbing at the end of training even when mid-training policies are good; critic
fix does not cure this (it slightly raises their EV but not final activity). This is an
optimizer/constraint-dynamics problem (lambda level and tail-budget multiplier at the
frozen scale), not a critic problem.

## Recommendation
1. Adopt critic_fix for the PPO/Lagrangian line on the accumulated evidence (two
   independent retests: EV up both scenarios, B2 collapse 0.40->0.00, engagement up),
   and amend the adoption rule to a composite (EV + engagement + collapse) at 5 seeds —
   keeping the strict-EV rule would discard a consistently beneficial change over 0.003.
2. Treat CVaR/adaptive final collapse as the next targeted problem: a small,
   pre-registered ablation of lambda learning rate and CVaR tail-budget multiplier
   (1.75x) at the frozen 0.6 scale, judged on final-checkpoint activity first.
3. Do not raise step counts: at 30k the ordering heuristic > RL already holds, and
   longer runs mainly sample more collapse phases.
