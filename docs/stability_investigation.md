# MOSAIC — Training Stability Investigation

## Phase 1: Evidence (scripts/diagnose_collapse.py, experiments/diagnosis_ppo_B2.json)
Chunked probes (fixed validation obs, KL vs previous chunk, deterministic val rollouts):

- **Not entropy collapse.** Policy entropy stays 2.55–2.85 nats (max ln27=3.30) through 200k
  in both seeds, including collapsed checkpoints. Diversify/explore never selected; the
  argmax flips wholesale between all-recommend and all-pause across chunks.
- **Bistable oscillation, not seed quality.** Seed 0 collapses at ~51k, recovers at ~72k,
  collapses again ~82k; seed 1 collapses ~31–61k, recovers, ends collapsed. Earlier
  "seed 0 collapsed, seed 1 active" was a snapshot of oscillation phase.
- **Large per-chunk policy swings.** Approx KL 0.10–0.31 per 10k steps accompanies flips.
- **Collapse signature:** episode length 32.6 (pause to horizon-ish) vs 11–13 active
  (recommending ends episodes early via trust/fatigue termination hazard).
- **Reward density (random policy):** 24.7% of steps positive, median 0, mean 0.041,
  p90 0.17 — moderately sparse, not degenerate. Combined with ~12-step active episodes,
  the engagement signal per episode is small (~0.5), so critic noise can flip advantage sign.
- Existing trainer logged no entropy/loss/KL/clip/grad diagnostics — that blindness is
  itself a root-cause contributor. Actor/critic loss, clip fraction, grad norms were not
  recoverable from old artefacts (sweeps saved no checkpoints); probe values above are
  externally measured equivalents. Masking and RNG streams verified correct (masked
  actions raise; per-episode seeds now derive from trainer seed).

**Root cause (ranked):** (1) advantage/critic oscillation under sparse per-episode signal
+ early termination, producing bistable recommend<->pause flipping; (2) insufficient entropy
regularisation at 0.01 to damp flips; (3) no checkpoint selection, so final-step snapshots
randomly land in collapsed phases. NOT primarily entropy collapse, masking, or RNG.

## Phase 2+3: Checkpoint selection (mosaic/checkpointing.py)
Validation split only (seed namespace 2000; training and ID/OOD/test disjoint). Every 10k:
snapshot, evaluate, record. Feasible = all validation cost_mean <= reference BUDGETS
(never relaxed). Feasible -> max engagement (tie: trust, worst-group, earlier step);
none feasible -> min normalized violation, flagged infeasible. Final and best-validation
checkpoints saved separately (experiments/stability/*/final.pt, best_validation.pt,
selection.json) with collapse flags and checkpoint collapse rate — instability is reported,
not hidden. Caveat: at current budgets all probed checkpoints were feasible (constraints
still non-binding on validation means); the infeasible path is unit-tested, not yet exercised live.

## Phase 4: Entropy ablation (50k, seeds 0–1, one factor at a time)
| config | final eng (s0/s1) | collapse | best-val eng |
|---|---|---|---|
| ent 0.01 constant (original) | 0.00 / 0.00 (both collapsed) | ckpt rate 0.20/0.60 | 0.61 / 0.71 |
| **ent 0.03 constant** | **0.42 / 0.40 (none)** | **0.00 / 0.00** | 0.50 / 0.53 |
| ent 0.03 -> linear decay | 0.44 / 0.40 | 0.20 / 0.00 | 0.71 / 0.49 |
Higher constant entropy trades peak engagement for reliability. **Updated default:
ent_coef=0.03 constant** (PPOTrainer); 0.01 kept as named ablation baseline.

## Phase 5: Reward density + PBRS ablation
Density measured above. PBRS tested as specified: F = gamma*Phi(s') - Phi(s),
Phi = visible satisfaction (obs index 2), terminal Phi=0 — policy-invariant in the
Ng et al. sense up to the observable-proxy approximation. Result: no stability gain
(final collapse in seed 1, ckpt collapse 0.20 both seeds; best 0.55/0.48). Shaping is
NOT adopted; original reward preserved. Sparsity contributes via critic noise, but
entropy regularisation, not shaping, addressed the flipping.

## Phase 6: Proposed experiment (NOT launched)
5 seeds x {greedy_engagement, heuristic, ppo, lagrangian, cvar, adaptive} x scenarios
B1–B5, 100k steps, checkpoint every 10k with the selector above, validation split for
selection, ID + OOD test reported separately for final AND best-validation checkpoints,
paired per-scenario comparisons, bootstrap CIs + effect sizes, collapse rate per mode
as a headline metric. Hypotheses pre-registered: ent 0.03 cuts collapse rate vs the
0.01 ablation arm; constrained modes separate from PPO only where validation costs bind.
