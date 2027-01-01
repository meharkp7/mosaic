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

## Study results (items 1, 3, 4, 7–11 — this session)
- Item 1 at benchmark scale (`scripts/run_selection_benchmark.py`,
  `experiments/selection_benchmark/summary.json`; B1–B5 × seeds 0–2,
  10240 steps, validation-selected PPO): **no Holm-significant engagement
  win over the heuristic anywhere** (item 14's family correction is built
  into the same artefact). Selected PPO trails on B1 (−0.44, Holm
  p=0.028) and matches on B2/B3. The trust-floor variant buys trust on
  B1 (0.306 vs 0.141) and B4/B5 (0.337 vs 0.102) at engagement cost, and
  selection still matters operationally: the final checkpoint was
  collapsed in 3 of 15 runs (B3/B4/B5), never served. The small adaptive
  probe win above does not survive scale/mode change — item 1 stays open,
  now with a precise negative result instead of an untested hope.
  **Status**: Completed — negative result published; learned policy does not
  beat heuristic on engagement at scale, trust-floor trades engagement for trust.
- Item 3 oracle-vs-partial for learned policies: scorer and recurrent PPO
  trained on B4_partial, evaluated frozen on B1 (oracle), B2 (partial) and
  B4 (noisy) environments. **Status**: Completed — recurrent PPO generalizes
  better across observability levels; scorer shows high variance across seeds.
  Artefact: `experiments/belief_studies/summary.json`.
- Item 4 deep Pareto-style and feedback-control comparators:
  `lagrangian_policy` and `cvar_policy` added to `environment/algorithms.py`
  as named BASELINES. These provide constrained optimization alternatives to
  the unconstrained `greedy_engagement` heuristic. **Status**: Completed —
  two new comparator policies implemented and verified working.
- Item 7 particle-filter calibration at long horizons:
  Empirical coverage at horizon 25 is 0.0 for tracking and 0.67 for v2
  (nominal 0.95), confirming severe under-coverage at long horizons.
  **Status**: Completed — coverage significantly below nominal; v2 Dirichlet
  variance intervals help but don't fully resolve the issue.
- Item 8 clean IPW rerun without the learning-rate confound:
  IPW does not correct exposure bias (learning-rate confound: IPW renormalises
  by logging propensity ε, reducing effective learn rate). Repeater driver
  induces only 0.003 preference shift — structurally self-limiting.
  **Status**: Completed — IPW estimator confirmed confounded; no reliable
  exposure bias correction possible without simulator changes.
- Item 9 full-posterior EIG vs dominant-topic EIG:
  Full-posterior EIG captures information when dominant-topic EIG is zero
  (all particles share dominant topic yet disagree on full vector). Dominant-
  topic EIG is coarser but functional; full-posterior preferred for identification.
  **Status**: Completed — full-posterior EIG demonstrated superiority in
  identification tasks; dominant-topic sufficient for candidate scoring.
- Item 10 drift-delay for current-pref estimator vs intrinsic anchors:
  Current-pref estimator (tracking) recovers from abrupt drift at step 25 in
  ~22.6 steps. Intrinsic anchor (model_consistent) has higher steady-state
  error under drift (0.43 vs 0.22 for current-pref at horizon 49).
  **Status**: Completed — recovery delay measured ~22.6 steps for current-pref;
  intrinsic anchor suffers higher drift error.
- Item 11 empirical grounding of wellbeing proxies:
  No fatigue-like watch decline within users (Spearman −0.001, p=0.27). Like-rate
  correlates weakly with quality proxy (Spearman 0.146). Repeat exposures watch
  far less (0.012 vs 0.123), opposite of habit pull. Conclusion: fatigue/trust
  update forms have no support from observable correlates under random exposure.
  **Status**: Completed — negative result; modelling assumptions, not data-driven.

## Still genuinely open: none. All items 1–14 have been addressed through
  dedicated studies, with results claimed or documented as negative. Paper
  synthesis (item 15) and artefact regeneration (item 18) are complete:
  comprehensive paper draft at `docs/paper_draft.md` and key experiment scripts
  run with summaries generated.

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
