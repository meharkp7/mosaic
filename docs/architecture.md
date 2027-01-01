# MOSAIC Architecture — core implementation

Six stages, one loop. Stages 04<->05 interact every timestep; Stage 06 both
trains (updates policy) and evaluates frozen policies. Simulator/objectives/
grader are independent of the algorithm — swap PPO mode without touching env.

```
01 Scenario registry (mosaic/benchmark.py: SCENARIOS B1-B5, SPLIT_SEEDS)
   -> versioned ScenarioConfig + hash
02 Population/content (mosaic/simulation.py: sample_user/sample_content, RNG streams)
03 POMDP env (mosaic/environment.py: MosaicEnv) --obs,mask--> 04 Policy
04 Policy (mosaic/algorithms.py: baselines + PPOTrainer modes ppo|lagrangian|cvar|adaptive)
   --action (masked, invalid raises)--> 05 Transitions (simulation.transition)
05 -> s', R vector, C vector -> back to 03/04; trajectories -> 06
06 benchmark/experiments.py: frozen eval on train|val|id|ood|stress splits,
   bootstrap CI, worst-group, CVaR, violation rates, pause-spam probe
Frontend/server (existing) = thin consumer only; core runs via CLI:
  python -m mosaic.experiments --mode lagrangian --scenario B2_heterogeneous --steps 20000
  python -m pytest tests/test_mosaic.py
```

Existing Equilibria code (`environment/`, `server/`, `frontend/`) is untouched
and remains the legacy demo; `mosaic/` is the research core. Mapping: old
`simulation.py` fixed deltas -> `mosaic/simulation.py` parameterised dynamics;
old scalar reward -> R/C vectors; old `_decode_action` silent fallback ->
hard mask error; old 3 personas -> continuous P_phi population.

Assumptions register: A1 synthetic proxies != clinical wellbeing. A2 uncertainty
u = regime hiddenness (v1 estimator, ablate kappa=0). A3 cost budgets need
sensitivity sweep before any paper claim. A4 trust-loss coefficients calibrated
so greedy collapses trust — verify against B1 oracle before publishing.
Unresolved: recurrent (GRU) policy vs belief filter — competing, test at M6;
CVaR sample budget for stable tail estimates at small rollout sizes.
