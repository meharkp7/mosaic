# MOSAIC — Consolidation Record & Remaining Work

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
3. Recurrent/GRU PPO for partial observability — never implemented; learned-policy oracle-vs-partial study missing.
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
12. Cross-session retention/recovery (users still reset per episode).
13. Remaining reward-hacking probes (subgroup sacrifice, termination exploitation).
14. Statistical power: several key comparisons at 2–5 seeds / 20 episodes, no multiple-comparison correction across the full matrix.
15. Paper synthesis + 2026 prior-art positioning (evidence exists, manuscript does not).
### Application/engineering
16. Session PPO serving: /step/ppo now 404s by design; serving a research checkpoint in-session is unimplemented (frontend hides PPO when unavailable).
17. Frontend: no unit/e2e tests; dashboard covers research summaries but not interactive policy training.
18. Reproduce script covers the core subset, not every phase artefact regeneration.
19. No git repository in the workspace (all checkpoints are file artefacts); CI workflow exists but has not been run against the consolidated tree outside this session.
20. YAML configs are documentation-only; scenario configuration still lives in code by design.
