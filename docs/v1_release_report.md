# MOSAIC v1.0 release report (v0.9 → v1.1 + paper draft)

## v0.9 — repository, CI, data pipeline
- Git initialised (`main`); `.gitignore` audited so the 46GB KuaiRand raw data, derived caches, `node_modules`, and `*.pt` checkpoints are excluded (first commit 4.5MB, dataset-free). CI (`.github/workflows/python-app.yml`) installs the fixed dependency chain; `pip install --dry-run -r requirements-dev.txt` resolves.
- Broken packaging fixed on the way: missing `environment/requirements.txt` created, deploy requirements now include scipy/pandas and drop unused stable-baselines3, wheel build-backend fixed (`setuptools.build_meta`), `server` entry point corrected to `server.app:main`.
- Data pipeline: `scripts/prepare_kuairand.py` verifies raw files, builds the tag cache, writes `KuaiRand-27K/derived/manifest.json` (SHA-256 of the random log, row/user/video counts, split counts, eligible-user count 3530); `--check` verifies a checkout in seconds. Dataset load measured at 3.1s, so no store rewrite was needed.

## v1.0 — benchmark freeze + science gaps
- Freeze protocol in `docs/benchmark_v1.md` (scenarios, splits, budgets, selection, reporting, KuaiRand rules, known limitations); `VERSION` and package version set to 1.0.0.
- Collapse: lambda is inactive in the collapsing regime (episode costs below tightened budgets; lam_cap/lam_lr ablations trajectory-identical), so collapse is a meta-action advantage-basin effect. `adv_groupwise` prevents final collapse at seeds 0/1 (1.072/0.920 vs 0.000/0.874) but not seed 2 (0.140 vs 0.909) — recorded in `scripts/run_collapse_fix.py` + `experiments/v1_freeze/collapse_fix.json`; not adopted as default, checkpoint selection remains the serving guarantee. Trainer also gained `lam_cap` (default preserves prior behaviour) and the critic std-floor gradient fix.
- Pacing confirmed across 5 independent batches (`run_v1_freeze.py`): fatigue wins 5/5 (0.07–0.17 vs 0.39–0.69), engagement wins 3/5, means 0.991 vs 0.948.
- Termination signal interpreted: a habit-maximising farmer does not raise per-step engagement (0.0306 vs 0.0302) or shorten episodes, so the probe's 1.41x hazard ratio is reverse causation, not a farmable channel.
- Baseline suite extended (`wellbeing_greedy`, `diverse_greedy` in `BASELINES`) and evaluated on B2 and on B5 with the correct `ood_test` split (heuristic leads B5 at 0.818).

## v1.1 — package, serving, dashboard
- `mosaic_bench-1.0.0` wheel builds and contains all 19 environment modules (build verified, wheel not published).
- Serving: structured `mosaic.server` logging, LRU session cap (`MOSAIC_MAX_SESSIONS`, default 100, unit-tested), `/policies` reports a checkpoint version tag (path, SHA-256 prefix, train steps, benchmark reference).
- Dashboard: synthetic-vs-real story panel (KuaiRand heuristic vs PPO numbers with the trust read, plus the negative-grounding note) fed by `/mosaic/kuairand-summary`; production build passes.

## Paper
`docs/paper_draft.md`: full draft (abstract, benchmark, both tracks, protocol, results including all documented negatives, reproducibility, limitations, conclusion) written strictly from frozen artefacts. Citations/positioning against 2026 prior art remain the writing pass's job and are marked as such in the draft — no prior-art claims are fabricated.

## Verification
69 tests passed (project coverage gate included), frontend build passed, `prepare_kuairand.py --check` OK, live TestClient checks for reset/PPO/policies passed. Everything above is committed on top of the v1.0 initial commit.
