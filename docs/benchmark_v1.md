# MOSAIC Benchmark v1.0 — frozen protocol

This document freezes the benchmark so numbers are comparable across runs and papers. Anything not listed here may change; anything listed needs a version bump.

## Scenarios (synthetic, `environment/benchmark.py:SCENARIOS`)

| ID | Family | Obs | Notes |
|---|---|---|---|
| B1_stationary | B1 | oracle | stationary |
| B2_heterogeneous | B2 | partial | reference scenario |
| B3_drift | B3 | partial | drift_rate=0.01, abrupt_at=25 |
| B4_partial | B4 | noisy | noise=0.08, missing=0.25 |
| B5_shift | B5 | noisy | + pop_shift=1.0; evaluate with split=`ood_test`/`stress` |

Splits use disjoint seed namespaces (`SPLIT_SEEDS`: train 1000, val 2000, id_test 3000, ood_test 4000, stress 5000). Validation is the only namespace for checkpoint selection; test namespaces are never used for selection or tuning.

## Budgets and selection

Reference cost budgets `BUDGETS = [12, 3, 3, 2]` (fatigue, manip, habit, trust-degradation per episode) are never relaxed. Checkpoint selection: among validation-feasible checkpoints take max engagement (ties: trust, worst-group, earlier step); if none feasible, min normalized violation. Final checkpoints are always reported beside selected ones, with collapse flagged (validation engagement < 0.05 and recommend fraction < 0.10).

## Reporting protocol (required for a comparable number)

- Frozen policy, at least 20 episodes per scenario (30 for headline comparisons), identical episode seeds across policies.
- Report genuine engagement, final trust, worst-group engagement, violation rate, and CVaR cost — never engagement alone.
- Policy-family comparisons vs the heuristic baseline use paired per-episode tests with Holm correction (`compare_policies_corrected`).
- Reference policies: baselines in `environment/algorithms.py:BASELINES` (including `wellbeing_greedy`, `diverse_greedy`) and `PacingPolicy(pause_every=4)` as the fatigue reference.

## KuaiRand track (real data)

- Replay source: random-exposure log only (`is_rand=1`); standard logs are biased and not replayed.
- User splits: deterministic hash 60/20/20 (`user_split`); a user is in exactly one split.
- Temporal rule with cutoff 20220501: `pref0` from clicks strictly before, replay from rows on/after.
- Every replay number must report `replay_frac_of_recommends`, `source_counts` (including `empirical_exhausted`), and eligible-user coverage (`min_replayable=12`).
- OPE: IPS/SNIPS/DM/DR with known uniform propensities, final estimates clipped to [0,1], bootstrap CIs reported; rankings are directional.

## Known v1.0 limitations (frozen with the benchmark)

Wellbeing latents have no real-data ground truth (negative grounding on KuaiRand correlates); adaptive/PPO training can still collapse mid-training (groupwise advantage helps 2/3 seeds; checkpoint selection is the serving guarantee); belief intervals undercover at long horizons (0.74 vs 0.95 nominal); cross-session trust carryover as implemented is harmful and out of scope for v1.0 claims.
