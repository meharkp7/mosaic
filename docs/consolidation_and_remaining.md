# MOSAIC — Consolidation Record & Remaining Work

## Progress update (engineering + collapse fix)
Closed since the list below was written:
- Item 16 (session PPO serving): synthetic `/step/ppo` now trains on demand
  (validation-selected, persisted under `experiments/session_ppo/`) instead of
  404ing; KuaiRand checkpoint serving unchanged. See `server/main.py`
  `_synthetic_ppo_trainer` and `tests/test_server_ppo.py`.
- Item 17 (frontend tests): `frontend/tests/` runs on the built-in
  `node --test` runner (research-helper units) and CI has a frontend job
  (test + build). Component/e2e coverage is still open.
- Item 2 (final-checkpoint collapse), engineering half: `environment/
  experiments.py` and `environment/sweep.py` — the two training paths that
  shipped final weights — now train via `train_with_selection`, so saved and
  evaluated policies are best-validation snapshots and the final checkpoint
  is always reported separately. Probe (`scripts/run_adaptive_selection_
  probe.py`, artefact `experiments/adaptive_selection/probe.json`, B2,
  adaptive, 10240 steps, seeds 0–1): seed 1 collapsed mid-training
  (validation engagement 0.012 at step 2560) and its final checkpoint fell
  to 0.175, while the selected snapshot scored 0.968 validation / 0.849
  id_test. Mean selected id_test engagement 0.874 vs heuristic 0.784 —
  the selected learned policy beats the heuristic on engagement in this
  small probe (2 seeds, 10k steps; not a benchmark claim). Trust stays
  low for every policy here (selected 0.012–0.016, heuristic 0.102), so
  item 1 remains open on the trust/Pareto axis and at benchmark scale.
- Runner coverage: `experiments.py` 0%→93%, `sweep.py` 0%→87%,
  `cross_session.py` 63%→100% (`tests/test_runners.py`); Playground split
  from 918 lines into `components/playground/*`.

## Consolidation (this change)
Single codebase now: `environment/` is the only simulation/RL package
(research modules flattened from the former `environment/research/`),
`server/` is a slim MOSAIC API on that engine keeping the existing frontend
routes, `frontend/` unchanged in contract. No Equilibria code remains in
this repo (the user keeps a separate saved copy externally).

Removed (Equilibria legacy): environment/env_core.py, models.py, reward.py,
content.py, state_manager.py, utils.py, demo.py, train_rl.py, eval_rl.py,
heuristic_policy.py, rl_wrapper.py, plot_results.py, requirements.txt,
environment/tasks/ (legacy simulation.py was replaced by the research
simulation), inference.py, grader.py, server/ppo_agent.py,
server/sessions.py, tests/conftest.py, and legacy-only tests
(test_env_core, test_models, test_reward, test_simulation, test_state_manager,
test_tasks, test_demo, test_utils, test_eval_plot, test_rl_pipeline,
test_remaining, test_inference, test_server). Research tests all retained;
46 tests passing, frontend build passing, all summary endpoints 200.

## Everything left / to improve
### Research — algorithms
1. No RL policy beats the heuristic on engagement (open: training scale, critic, or environment property).
2. Adaptive PPO final-checkpoint collapse (~80%); CVaR trust cost at tail 2.5.
3. Recurrent/GRU PPO for partial observability — implemented (`RecurrentScorerActorCritic`, benchmark rows exist); learned-policy oracle-vs-partial study missing.
4. Deep Pareto-style and feedback-control baselines — named, never implemented as comparators.
5. Cumulative fatigue: paced episodic budget confirmed negative; a different mechanism (session pacing/recovery scheduling) is untested.
6. Unified controller with model_consistent belief (the intrinsic-recovery winner) — implemented as a belief kind, not yet evaluated inside the unified controller.
### Research — belief/identification
7. Particle-filter calibration at long horizons (coverage 0.17–0.23); Dirichlet-variance intervals for v2.
8. Clean IPW rerun without the learning-rate confound.
9. Full-posterior EIG (dominant-topic version was too coarse).
10. Drift-delay measured for current-pref (not intrinsic anchors) under long drift.
### Simulator/benchmark
11. Empirical grounding of wellbeing proxies (still purely synthetic); coefficient/budget sensitivity beyond the 0.6 calibration.
12. Cross-session retention/recovery — implemented (`CrossSessionEnv` carry-over with gap decay, 100% test coverage); long-horizon retention study still open.
13. Remaining reward-hacking probes (subgroup sacrifice, termination exploitation).
14. Statistical power: several key comparisons at 2–5 seeds / 20 episodes, no multiple-comparison correction across the full matrix.
15. Paper synthesis + 2026 prior-art positioning (evidence exists, manuscript does not).
### Application/engineering
16. Session PPO serving: /step/ppo now 404s by design; serving a research checkpoint in-session is unimplemented (frontend hides PPO when unavailable).
17. Frontend: no unit/e2e tests; dashboard covers research summaries but not interactive policy training.
18. Reproduce script covers the core subset, not every phase artefact regeneration.
19. Git repository and remote exist; checkpoints remain file artefacts. CI ran green at 7bb402e, then failed at 10becfc with zero jobs (invalid `node-version: [20]` list in the new frontend job) — fixed to a scalar in the next commit; first green run of the consolidated tree still pending that push.
20. YAML configs are documentation-only; scenario configuration still lives in code by design.
