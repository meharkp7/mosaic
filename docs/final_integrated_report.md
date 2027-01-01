# MOSAIC — Final Integrated Report

## Integration (the `mosaic/` folder question)
The separate `mosaic/` folder was scaffolding from building the research
core beside the legacy app without breaking it. It is now removed: all
research code lives in `environment/research/` (types, simulation,
environment, algorithms, benchmark, checkpointing, amplification,
causal/unified/probing controllers), imports updated across 39 files,
legacy `environment/` + `server/` + `frontend/` run on it, and the full
suite passes (105 tests). Repo finish work added: LICENSE (MIT),
CITATION.cff, configs/README.md (scenarios documented, config in code),
scripts/reproduce.py (fingerprints Phase 6–10 before/after; verified
untouched). Frontend production build passes; the research dashboard now
renders scenario/policy comparison, preference identifiability with
calibration, long-session induced-shift results, and Phase-10 verdicts
from the aggregated `/mosaic/research-summary` endpoint (all experiment
artefacts, no hardcoded values). Two sub-agents were used in parallel for
the frontend dashboard and repo-finish files; their work is integrated.

## This cycle's research results (experiments/final_stage/)
**Model-consistent belief — the one clear win.** Making each particle's
preference evolve by the simulator's own reinforcement+drift transition,
with a fixed anchor whose weighted posterior IS the intrinsic estimate,
fixes the double-counting that sank the inversion estimator. Intrinsic
error: natural 0.359 (vs tracking 0.439, debiased 0.416); long sessions
0.391 (vs tracking 0.546, debiased 0.419). It is the best intrinsic
estimator tested, by a wide margin in the regime where induced change is
material. Drift delay on intrinsic anchors is ~1 step by construction
(anchors should not move when current preferences drift — a stability
property, not tracking speed).
**Paced episodic budget — confirmatory, negative.** At frozen budgets,
first-step pacing cuts fallback rates (0.89 -> 0.55–0.58) but does not
improve engagement, trust, or fatigue on test. Episodic fatigue control
joins the settled negative results; habit remains the only harm dimension
any controller reliably reduced.

## What "complete" honestly means here
Done: one integrated codebase; episodic vector budgets (implemented,
tested, negative on fatigue); three generations of belief filters with a
model-consistent winner on intrinsic recovery; active/EIG probing
(negative); causal identification factorial; long-session regime;
trade-off benchmark (Phase 10 criteria T1/T2/T4 pass); full dashboard and
APIs on real data; 105 tests; reproducible artefacts Phase 6–10 preserved.
Not done / not claimed: no RL policy beats the heuristic on engagement;
no controller protects absolute trust/fatigue; adaptive PPO collapse;
preference identification in natural episodes remains weak (~0.36 at
best); no empirical (real-data) validation of wellbeing proxies; no paper
manuscript. "Nothing that has ever been made" is not a claim any honest
report can make — the defensible novelty remains the Phase 10 trade-off
benchmark plus stability methodology, now strengthened by a
model-consistent intrinsic-preference estimator that demonstrably beats
its predecessors in the long-horizon regime.
