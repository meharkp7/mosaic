# MOSAIC Phase 7 — Constraint Calibration & Critic Improvement

## Root causes (audited, not guessed)
**Identical constrained policies:** Phase 6 checkpoint costs sit at 11–52% of the reference
budgets (F 0.27–0.52, M 0.11–0.23, H 0.23–0.44, L 0.25–0.47 of d). With mean episode costs
that far below d, lambda stays 0 in nearly every update and Lagrangian/CVaR/adaptive are
mathematically the same policy as PPO. B4/B5 additionally share training distributions by
design (B5's shift applies at test). **Critic EV ~0.10:** oracle (B1) EV is only 0.148 vs
~0.09 partial, so hidden state is a minor part. Cost-critic loss (2.80) is 26x the
engagement-critic loss (0.107) on a shared trunk; horizon truncation is conflated with
true termination (no bootstrap); rollout boundaries truncate value targets at 0.

## Code changes (all behind flags; Phase 6 defaults preserved)
`PPOTrainer(critic_fix=True)`: terminal-only GAE masking + bootstrapping at truncation
and rollout boundary; per-head standardized critic targets so cost heads stop owning the
shared trunk. Factored `_gae` with a unit test proving baseline equivalence and the
truncation correction. Regression tests in tests/test_mosaic.py (78 total, all passing).
Phase 6 artefacts untouched.

## Critic ablation (30k, PPO, seeds 0–2, validation only)
| scenario | EV base -> fix | best-val eng base -> fix | final collapse base -> fix |
|---|---|---|---|
| B1 | 0.163 -> 0.214 (+0.051) | 0.391 -> 0.439 | 1.00 -> 0.67 |
| B2 | 0.113 -> 0.130 (+0.017) | 0.437 -> 0.580 | 0.33 -> 0.00 |
Pre-registered adoption rule (>=+0.03 EV on BOTH scenarios, no engagement drop) was NOT
met because the B2 EV gain is small, so critic_fix was NOT adopted for the final stage.
The direction is uniformly positive, though — the rule, not the fix, is what failed; a
5-seed retest of this single comparison is the cheapest high-value next step.

## Budget sensitivity (B2, validation only, then frozen)
Scale 0.4: binding 100% of updates but best-val recommend_frac 0.33 and engagement 0.138 —
over-constrained into near-inactivity. **Scale 0.6: binding 90%, recommend_frac 0.93,
best-val engagement 0.515 — pre-registered as chosen** (experiments/phase7/preregistration.json,
effective budgets [7.2, 1.8, 1.8, 1.2]) before any Phase 7 test evaluation. Scale 0.8:
binding 8% — back to non-binding. Constraints verified binding at 0.6 with active policies.

## Final comparison (frozen 0.6 budgets, 30k, seeds 0–2, test)
Heuristic still leads everywhere (B2/B5 id engagement 0.784 vs best RL 0.43/0.44).
But modes now genuinely differentiate at best checkpoints: B2 adaptive 0.431 >
lagrangian 0.354 > PPO 0.299; B5 lagrangian 0.440 > PPO 0.271, with distinct trust
profiles (lagrangian B5 id trust 0.06 vs PPO 0.38 at higher engagement). Final-checkpoint
collapse remains severe for CVaR and adaptive (100% on both scenarios) — checkpoint
selection rescues them, and those collapsed finals are reported in
experiments/phase7/final_results.json, not hidden.

## Recommendation for the next experiment
1. Retest critic_fix alone at 5 seeds (it improved every metric; only the strict EV
   threshold failed) and adopt/reject on that. 2. Run the binding-budget comparison at
   scale 0.6 — now frozen — at 5+ seeds with critic_fix as a crossed factor, since final
   collapse (CVaR/adaptive 100%) is now the dominant failure. 3. Do NOT raise steps until
   collapse at the frozen configuration is understood; 30k already separates the modes.
