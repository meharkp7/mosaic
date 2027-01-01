# Experiment ledger (overnight run)
- Checkpoint: 88 tests @ start (verified), no git repo in workspace (file-level preservation used).
- Added TrackingBelief (12p) + UnifiedController (vector episodic budgets); budgets frozen from validation seeds 2000.
- Confirmatory: run_unified.py 20 eps, test seeds 3000, B1-B5, runtime 396s.
- Iteration 1 (diagnosed): horizon-check fallback rate 89-93% -> added episodic_check=first_step variant,
  regression test added, evaluated on VALIDATION seeds 2000 only (fallback 0.94->0.64, fatigue unchanged);
  NOT promoted to confirmatory results.
- Rejected: no changes to harm definitions, budgets post-hoc, or rewards at any point.
- Final: 94 tests passing; frontend build passing; endpoints all 200.
