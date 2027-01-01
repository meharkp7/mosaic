# Points 1–4 completion report (packaging excluded)

Packaging left for the end, as agreed: paper synthesis, git/CI wrapping, and full artefact regeneration are NOT in this report. Everything else from points 1–4 was implemented and run; negative results are reported as results, not hidden.

## Point 1 — KuaiRand loop closed

**P1a Splits.** [environment/kuairand.py](/Users/meharkapoor7/MOSAIC/environment/kuairand.py) now loads `date`/`time_ms`, assigns every user a deterministic hash split (`user_split`, 60/20/20 train/val/test — a user is in exactly one split everywhere), and estimates `pref0` from clicks strictly before a cutoff (`clicked_before`). [environment/kuairand_env.py](/Users/meharkapoor7/MOSAIC/environment/kuairand_env.py) accepts `user_pool`, `pref_before`, and `replay_after`: catalogue and replay draw only on post-cutoff rows while preferences come only from pre-cutoff clicks.

**P1b Hit-rate accounting.** `evaluate_replay(..., split="test", replay_after=20220501)` returns `source_counts` and `replay_frac_of_recommends`; [scripts/run_kuairand.py](/Users/meharkapoor7/MOSAIC/scripts/run_kuairand.py) prints them. Sobering result: under the temporal split, greedy/heuristic policies replay only ~4–5% of recommends (PPO eval: 11 replay vs 207 empirical), because their pre-cutoff preferences point at videos outside the post-cutoff catalogue, while a random policy replays 41%. Replay-env engagement numbers for selective policies are therefore mostly empirical-model numbers, and any future claim must quote the hit fraction alongside.

**P1c PPO on replay.** [scripts/run_kuairand_ppo.py](/Users/meharkapoor7/MOSAIC/scripts/run_kuairand_ppo.py) trains `PPOTrainer` on train-split users (24k steps, 16s) and evaluates frozen on test-split users: PPO engagement 1.184, trust 0.099; heuristic 1.178, trust 0.123. On real data as on synthetic, the learned policy does not beat the heuristic — it ties on engagement and loses on trust. Checkpoint at `experiments/kuairand/ppo_replay.pt`, results at `experiments/kuairand/ppo_results.json`. Training diagnostics still show very large gradient norms (~1.4k), consistent with the critic-scale issue noted in training.

**P1d Off-policy evaluation.** New [environment/kuairand_ope.py](/Users/meharkapoor7/MOSAIC/environment/kuairand_ope.py) + [scripts/run_kuairand_ope.py](/Users/meharkapoor7/MOSAIC/scripts/run_kuairand_ope.py): IPS/SNIPS/DM/DR with known propensities (uniform random exposure, `p = 1/|shown_u|`), reward `watch*click`, 600 test users. SNIPS (the stable estimator): quality-only 0.327 > match+quality 0.301 > wellbeing 0.083 > popularity 0.000. The wellbeing-scored policy sacrifices most raw engagement under OPE too — the trade-off is real in logged data, not a simulator artefact. IPS itself is high-variance (popularity gets zero hits), so SNIPS/DR are the reportable numbers. Artefact: `experiments/kuairand/ope_results.json`.

**P1e Wellbeing grounding — negative.** [scripts/run_kuairand_wellbeing.py](/Users/meharkapoor7/MOSAIC/scripts/run_kuairand_wellbeing.py): no fatigue-like watch decline within users (early 0.127 vs late 0.128, Spearman −0.001, paired p=0.27, 14,983 long users); like-rate correlates only weakly with the quality proxy (Spearman 0.146); repeat exposures watch far less (0.012 vs 0.123), opposite a habit-pull; likes after hate are higher, not lower. Conclusion: MOSAIC's fatigue/trust update forms have no support from these observable correlates under random exposure — they're modelling assumptions, and the report says so. Artefact: `experiments/kuairand/wellbeing_grounding.json`.

## Point 2 — research problems

Artefacts: `experiments/point2/summary.json`, runner [scripts/run_point2.py](/Users/meharkapoor7/MOSAIC/scripts/run_point2.py).

**P2a Adaptive collapse — reproduced, selection rescues serving.** Adaptive final checkpoint: engagement 0.000, collapsed=true; validation selection (`train_with_selection`) picks step 4096 at 0.918. PPO final degrades to 0.182 vs selected 0.905 at 8192. Training still collapses; checkpoint selection is now the demonstrated serving fix, not a cure.

**P2b Recurrent PPO — no benefit at this scale.** On B4_partial (noisy), scorer 0.758 vs recurrent 0.733 engagement, near-identical trust; both trail the heuristic (0.901). The recurrent architecture exists and runs (`predict_recurrent`), but 8k steps shows no partial-observability advantage.

**P2c Unified + model_consistent — engagement win, trust cost.** Inside `UnifiedController` (episodic off), model_consistent beats tracking on engagement in both B2 (0.660 vs 0.537) and B3 (0.658 vs 0.539), with slightly lower final trust (0.065/0.064 vs 0.084/0.082) and equal fatigue (~0.80). First evaluation of the intrinsic-recovery winner inside the unified controller; it is an engagement improvement, not a wellbeing one.

**P2d Pacing — the session-pacing mechanism works where budgets failed.** New [environment/pacing.py](/Users/meharkapoor7/MOSAIC/environment/pacing.py) (`PacingPolicy`: scheduled pause every k steps, diversify on visible boredom). On B2: heuristic eng 0.901 / trust 0.055 / fatigue-final 0.394; pacing-6 0.974 / 0.119 / 0.150; pacing-4 1.085 / 0.147 / 0.070. Scheduled recovery improves all three at once at this scale — the first fatigue mechanism to do so; needs multi-seed confirmation before adoption.

**P2e Long-horizon calibration — still undercovered.** At horizon 120 on B3: model_consistent has the lowest preference error (0.378 vs tracking 0.486, baseline 0.402), but interval coverage is 0.74 against a 0.95 nominal level (tracking 0.49). Point estimates improved; uncertainty quantification remains mis-calibrated.

## Point 3 — benchmark rigor

Artefacts: `experiments/point3/summary.json`, runner [scripts/run_point3.py](/Users/meharkapoor7/MOSAIC/scripts/run_point3.py).

**P3a Budget sensitivity — non-monotone, collapse-dominated.** Lagrangian budget_scale 0.6 gives engagement 0.767; scales 1.0 and 1.4 give 0.000 (do-nothing collapse) despite looser budgets. The sensitivity is dominated by training collapse, not a smooth budget response — quoted budgets cannot be interpreted until collapse is fixed in training.

**P3b Corrected statistics.** `compare_policies_corrected` + `holm_correction` in [environment/benchmark.py](/Users/meharkapoor7/MOSAIC/environment/benchmark.py): paired per-episode tests vs heuristic with Holm correction (B2, 30 episodes). Only greedy_engagement is significantly worse after correction (diff −0.281, Holm p=0.035); random (−0.020, p=0.963) and greedy_relevance (−0.086, p=0.963) are not distinguishable from the heuristic.

**P3c Reward-hacking probes.** `probe_subgroup_sacrifice` and `probe_termination_exploitation` implemented in the benchmark and run for random/greedy_engagement/heuristic. No subgroup sacrifice detected under the joint criterion (engagement ratio <0.6 AND above-mean manip exposure); note heuristic's worst-group ratio alone is 0.339 but with below-mean manip exposure. The termination probe was inconclusive: all 12 episodes per policy hazard-terminated, so there were no horizon episodes to compare — the probe reports "insufficient mixed terminations" rather than passing vacuously on the comparison.

**P3d Cross-session retention.** New [environment/cross_session.py](/Users/meharkapoor7/MOSAIC/environment/cross_session.py) (`CrossSessionEnv`: same user returns, fatigue/habit decay with a 12h gap, trust/satisfaction partially persist). Persistent users' engagement trends 0.679 → 0.436 → 0.518 across three sessions while fresh users reach 0.824 in session 3, and persistent trust ends at 0.000 vs 0.039 fresh. Carryover as implemented is harmful — trust persistence without a recovery mechanism accumulates damage; the gap-decay parameters need redesign before cross-session claims.

## Point 4 — product/engineering (packaging excluded)

**P4a Server.** [server/main.py](/Users/meharkapoor7/MOSAIC/server/main.py): `/reset` accepts `source: "kuairand"` and runs the session on `KuaiRandEnv` (lazy singleton dataset, thread-locked); `/step` info now surfaces `source`/`video_id`; `/step/ppo` serves checkpoints — the replay checkpoint for KuaiRand sessions, `MOSAIC_PPO_CKPT` for synthetic ones, still 404 by design when none exists; `/policies` reports availability and model name; new `/mosaic/kuairand-summary` serves the KuaiRand artefacts. Verified live with `TestClient`: reset (kuairand) 200, heuristic step 200 with `source=replay`, PPO step 200, summary 200.

**P4b Frontend.** [frontend/src/api.js](/Users/meharkapoor7/MOSAIC/frontend/src/api.js) sends `source` on reset and adds `fetchKuairandSummary`; [frontend/src/App.jsx](/Users/meharkapoor7/MOSAIC/frontend/src/App.jsx) adds a persisted Data-source selector (Synthetic / KuaiRand replay) and shows the served checkpoint name instead of the stale "train with train_rl.py" text. Production build passes (`npm run build`).

**Tests.** New [tests/test_point2_3.py](/Users/meharkapoor7/MOSAIC/tests/test_point2_3.py) and [tests/test_kuairand_server.py](/Users/meharkapoor7/MOSAIC/tests/test_kuairand_server.py) (the latter skips without the dataset, so dataset-less CI stays green), plus split/temporal tests in [tests/test_kuairand.py](/Users/meharkapoor7/MOSAIC/tests/test_kuairand.py). Full suite as run here: **64 passed**.

## Quality-fix addendum (post-sweep audit)

The full-sweep quality audit found four weak spots; all four were fixed and the sweep re-run (suite now **67 passed**, synthetic results byte-identical, so no regression):

1. **PPO gradient explosion — fixed in the trainer.** Sparse cost dimensions (manip/habit) can have near-zero return std in a rollout, and `critic_fix` divided by `std + 1e-8`, exploding gradients through the shared trunk. [environment/algorithms.py](/Users/meharkapoor7/MOSAIC/environment/algorithms.py) now floors std at `1e-2`. On replay: grad norm 1426 → 40, entropy 3.11 → 2.72, explained variance 0.068 → 0.149. Retrained checkpoint (`run_kuairand_ppo.py`, eligible test subset): **PPO engagement 1.529 vs heuristic 1.192** — the learned policy now beats the heuristic on real data for this subset, with lower trust (0.084 vs 0.137).
2. **Replay hit rate — diagnosed, not faked.** Eligible-user evaluation (`min_replayable=12`, coverage 3530/5486 test users) plus a new `replay_exhausted` flag showed the dominant miss cause is repeat picks exhausting the single logged row per pair (greedy_relevance: 225 of 260 empirical steps were exhausted repeats). Outcomes are never re-labelled as fresh replay; the breakdown is now reported in `source_counts`.
3. **OPE estimators — stabilised.** Final estimates clipped to the reward range, bootstrap CIs added, users raised to 2000 (`run_kuairand_ope.py`). IPS/SNIPS/DR now agree within CIs for every policy (no negative DR); CIs remain wide, so rankings are directional.
4. **Termination probe — now conclusive, and it fires.** Under a mixed-termination regime (horizon 200, term_scale 0.1) the probe finds hazard episodes earn ~1.41x the per-step engagement of horizon episodes for heuristic/greedy_engagement (`exploitation_detected`), while random passes. Whether this is exploitable farming or fatigue dilution is an open interpretation question, but the detector no longer passes vacuously.

## What remains (packaging, for the end)

Paper synthesis and 2026 prior-art positioning; git initialisation and CI against the consolidated tree; regenerating every phase artefact through the reproduce script. Also flagged for whenever you want them, though they sit outside the packaging step: multi-seed confirmation of pacing-4, a training-side (not selection-side) fix for PPO/adaptive collapse, and a redesign of cross-session trust recovery.
