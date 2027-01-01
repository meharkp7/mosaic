# MOSAIC — RL Policy Optimisation Report

Framing (per direction): the goal is the best achievable RL outcome, not
"beating the heuristic" as an end in itself. The heuristic remains a
privileged comparator (it reads the catalogue directly).

## Why the policy was weak — two structural causes, both fixed
1. **Observation withheld catalog metadata.** The recommender's own item
   relevance vectors were not in the observation, so the policy could not
   know what topic an item was about; catalogues are resampled per episode,
   so memorising item indices cannot work either. Item relevance (K) is now
   part of the per-item observation block (obs 161 -> 305 dims). This is
   legitimate recommender-side knowledge, not user-state leakage.
2. **Flat categorical head.** Comparable recommender-RL (SlateQ, slate
   generator-critic, list-wise DRL) scores items with a shared state-specific
   scoring function. MOSAIC now does the same: ScorerActorCritic encodes user
   context once and scores every item with a shared MLP over (context, item
   relevance+features+recency); meta actions keep a separate head; engagement
   and per-cost critics read the user context. Flat head retained as ablation.

## Ablation (equal 50k, PPO, B2, 3 seeds, validation-selected, test)
| policy | test engagement | trust | critic EV | final collapse |
|---|---|---|---|---|
| flat head | 0.472 ± 0.039 | — | 0.178 | 0.33 |
| **scorer (adopted default)** | **0.961 ± 0.041** | 0.025 | 0.198 | 0.67 |
Scorer doubles engagement and exceeds the heuristic's B2 engagement (0.784)
at best checkpoints — while burning trust, as an engagement-only objective
should be expected to. Final-checkpoint collapse remains the binding problem.

## Broader benchmark (scorer, 50k, 3 seeds, B1–B5)
PPO: B2 0.961 (trust 0.03), other scenarios 0.28–0.62 with high seed variance.
Lagrangian (frozen 0.6 budgets): trades toward trust in several scenarios
(B1 trust 0.81 at eng 0.15; B2 trust 0.65) but collapses finally in 67–100%
of runs and is not yet a reliable wellbeing policy either. Per-scenario
winners differ by mode — the engagement/trust operating point is now a
policy choice the benchmark can actually express, which it could not before.

## One-factor step (B2 PPO scorer; baseline eng 0.961, collapse 0.67)
Rollout 2048: eng 0.738, collapse 0.33. LR 1e-3: eng 0.559, trust 0.52,
collapse 0.33. Neither beats baseline engagement; both halve collapse.
Baseline (rollout 1024, lr 3e-4, ent 0.03) kept. LR 1e-3's trust-engagement
operating point is recorded as an interesting untested direction, not adopted.

## Next (ranked, not yet done)
1. Stability at the scorer operating point: collapse is now THE blocker —
   combine checkpoint selection with the collapse-reducing settings above
   and measure best-vs-final gaps at 5 seeds.
2. Trust-aware scorer training: Lagrangian trust instability with the new
   architecture (cost critics now read user context only).
3. Recurrent scorer for B4 (partial obs) — the scorer currently has no memory.
Artefacts: experiments/policy_ablation/, experiments/policy_benchmark/;
48 tests passing. No commits made (per instruction; git initialisation later).

## Addendum — stability, trust, recurrent (follow-up run)
5-seed stability matrix (B2 PPO scorer, best vs FINAL test engagement):
base (1024, lr 3e-4): best 0.669±0.388, final 0.027, collapse 0.80, gap 0.642.
rollout 2048: best 0.713, final 0.409, collapse 0.60. **lr 1e-3: best 0.717,
final 0.516, collapse 0.20, gap 0.201 — adopted as the trainer default**
(similar best, far better final; the earlier 3-seed baseline advantage was
seed luck, as suspected). With lr 1e-3, Lagrangian@0.6 on B2 reaches
eng 0.871±0.033, trust 0.17, zero final collapse (lam_lr 0.003 is worse and
unstable — not adopted). B4: feedforward scorer eng 0.817/trust 0.20 vs
recurrent scorer eng 0.890/trust 0.13, both collapse-free in 3 seeds —
recurrent is a modest engagement gain under partial observability, now
available as arch="recurrent" with per-env hidden-state handling.
Remaining: 5-seed confirmation of the lr-1e-3 Lagrangian operating point
across B1–B5, and recurrent at B5/OOD.

## Addendum 2 — 5-seed confirmation (lr 1e-3, scorer, 50k, B1–B5)
Best / final test engagement (mean over 5 seeds), heuristic in brackets:
B1: PPO 0.24/0.24 [1.21], Lagrangian 0.36/0.09 — both weak, trust ~0.7-0.8,
collapse 0.60. B1 (oracle, stationary) remains an outlier failure.
B2: PPO 0.72/0.52, Lagrangian 0.73/0.69 [0.78] — close, collapse 0.20/0.00.
B3: PPO 0.95/0.91 [0.79], Lagrangian 0.71/0.74 — PPO exceeds heuristic here.
B4: PPO 0.73/0.73, Lagrangian 0.76/0.77 [0.78] — near parity, collapse ~0.
B5 (OOD): PPO 0.70/0.60, Lagrangian 0.62/0.71 [0.82]; **recurrent PPO
0.78/0.77, collapse 0.00, tightest variance (±0.08)** — best RL on shift.
Trust at selected checkpoints is now 0.21–0.33 (vs ~0.02 in the first
scorer run): the lr change moved the whole operating point, not only
stability. Lagrangian no longer separates from PPO on trust at these
settings. Artefact: experiments/policy_benchmark/confirm5.json.
Remaining: B1's stationary-oracle failure (investigate separately before
any tuning), 5-seed recurrent on B3/B4, and a trust-targeted run at the
new operating point.

## Addendum 3 — B1 diagnosis, lr 2e-3 confirmation, recurrent B3/B4, trust-targeted Lagrangian

### B1 diagnosis (no tuning; probes on validation namespace, seeds 0–2)
The B1 failure is a **deterministic-argmax meta-action basin**, not a broken
learning signal:
- Random policy earns genuine engagement 1.063/episode in B1 (identical in
  B2/B4) — reward sparsity is ruled out.
- Policy entropy stays ~3.1 (max ~3.18); critic explained variance 0.14–0.33
  matches B2 — entropy collapse and critic failure are ruled out.
- Mid-training, the deterministic (argmax) policy sits on diversify/explore/
  pause (all zero genuine engagement by design) while the **stochastic**
  policy of the same network earns 1.047. "Collapse" is therefore an
  argmax-of-a-near-uniform-policy pathology; B2 shows the same mid-training
  basin and escapes it, B1 escapes slowest.
- Escape is a matter of training length, not scenario impossibility: B1
  seeds 1–2 trained to 100k escape at ~50–60k and reach validation
  engagement 1.47–1.71. At the 50k budget, 60% had simply not escaped yet.
- Ruled out as causes: oracle visibility (stationary+partial collapses the
  same; stationary+noisy is active at 20k), critic_fix (off delays escape,
  does not prevent the basin), entropy decay schedule (no effect at 20k),
  rollout 2048 (no escape at 50k).
- One plausible amplifier remains a hypothesis, not established: with
  engagement-only reward and per-rollout advantage normalisation, zero-reward
  meta actions can carry positive GAE advantage via the critic's value of
  post-recovery states, slowing item-logit separation. Not yet isolated.

### lr 2e-3 confirmation (PPO scorer, 5 seeds × B1–B5, 50k, frozen protocol)
Best / final test engagement, collapse, selected-checkpoint trust
(artefact: experiments/policy_benchmark/lr_confirm.json; runner:
scripts/run_lr_confirm.py; lr 1e-3 column is confirm5.json):
- B1: 0.98/0.97, coll 0.0, trust 0.08 (vs 0.24/0.24, 0.60, 0.80)
- B2: 0.92/0.94, coll 0.0, trust 0.12 (vs 0.72/0.52, 0.20, 0.33)
- B3: 0.94/0.86, coll 0.0, trust 0.07 (vs 0.95/0.91, 0.00, 0.21)
- B4: 0.91/0.87, coll 0.0, trust 0.05 (vs 0.73/0.73, 0.00, 0.32)
- B5: 0.82/0.76, coll 0.0, trust 0.08 (vs 0.70/0.60, 0.00, 0.30)
lr 2e-3 raises or matches best engagement everywhere, eliminates final
collapse at 50k in all 25 runs, and tightens variance — but moves the
operating point toward engagement: selected-checkpoint trust falls to
0.05–0.12. This is a Pareto shift, not dominance. **Adopted as the default
only where confirmed** (feedforward scorer PPO; other modes/architectures
keep lr 1e-3 — see PPOTrainer). Heuristic references: B1 1.21, B2 0.78,
B3 0.79, B4 0.78, B5 0.82 — lr 2e-3 PPO is at/above heuristic engagement on
B2–B5 except B1 (0.98 vs 1.21), before any wellbeing credit.

### Recurrent PPO (lr 1e-3, 5 seeds, queued confirmation)
- B3: best 0.82±0.13 vs feedforward 0.95 (lr 1e-3) / 0.94 (lr 2e-3) — worse.
- B4: best 0.90±0.09 vs feedforward 0.73 (lr 1e-3) / 0.91 (lr 2e-3) — its
  earlier advantage is matched by lr 2e-3 feedforward.
- Recurrent remains the confirmed choice only under shift (B5, Addendum 2:
  0.78/0.77, collapse 0.00 at lr 1e-3). Recurrent at lr 2e-3 is untested.
Caveat: checkpoint selection evaluates recurrent nets through the
non-recurrent predict path (hidden state carries across validation
episodes); selection for recurrent runs is therefore noisier than for
feedforward runs.

### Trust-targeted Lagrangian (budget_scale 0.4, lr 1e-3, B2, 5 seeds) — rejected
Best 0.24±0.33, collapse 0.60, trust 0.70: in 3/5 seeds the "trust" is
pause-farming (selected engagement ~0.00, trust 0.96). Tightening budgets
alone at this operating point buys trust through inactivity, the exact
failure the collapse reporting exists to expose. Trust targeting needs a
different mechanism (e.g. Lagrangian at lr 2e-3, or a trust floor in
selection), not a smaller budget; untested, not adopted.

## Addendum 4 — Constrained family and recurrent at lr 2e-3 (5 seeds, frozen protocol)
Artefact: experiments/policy_benchmark/lr2_constrained.json; runner:
scripts/run_lr2_constrained.py. Budget scale 0.6 frozen; nothing retuned.

### Constrained modes (scorer, budget 0.6) on B2 / B5
Best / final engagement, collapse, selected trust (PPO lr 2e-3 reference
from Addendum 3 in brackets):
- Lagrangian: B2 0.86/0.85, coll 0.0, trust 0.09 [PPO 0.92/0.94, 0.12];
  B5 0.83/0.88, coll 0.0, trust 0.14 [PPO 0.82/0.76, 0.08].
- CVaR: B2 0.88/0.81, trust 0.05; B5 0.82/0.79, trust 0.10, and the best
  worst-group engagement on B5 (0.79 vs PPO 0.73, Lagrangian 0.70).
- Adaptive: B2 0.83/0.57; B5 0.62/0.21, coll 0.20 — final-checkpoint
  instability returns for adaptive at lr 2e-3; validation selection rescues
  its best numbers, which is precisely the pattern reporting must not hide.
Verdict: at lr 2e-3 the constrained modes largely converge to the PPO
operating point. Lagrangian shows only a modest B5 trust gain (+0.06 at
equal engagement); there is no B2 trust separation. This matches the
binding audit: at selected checkpoints, validation cost means are
F=8.27, M=0.88, H=0.69, L=0.96 against training budgets [7.2, 1.8, 1.8, 1.2]
— only fatigue binds; manipulation, habit and trust-degradation budgets sit
slack, so the multipliers have little to differentiate. The constraint
machinery is correctly implemented but mostly non-binding at this operating
point; claiming a wellbeing advantage for it would not survive these numbers.

### Recurrent PPO at lr 2e-3 (explicit lr; default for recurrent stays 1e-3)
- B3: 0.94/0.80 vs feedforward 0.94/0.86 — equal best, worse final.
- B4: 0.96/0.96 vs feedforward 0.91/0.87 — best recurrent result anywhere.
- B5: 0.76/0.96 vs feedforward 0.82/0.76 — final exceeds the
  validation-selected checkpoint on the OOD split in several seeds, i.e.
  selection noise under shift, not a recurrent advantage.
Mixed; no default change. Recurrent's niche remains partial observability
(B4) and shift robustness at lr 1e-3 (Addendum 2), not a general upgrade.

## Addendum 5 — Meta-action advantage, trust-floor selection, statistical hardening

### Meta-action advantage amplifier — mechanism confirmed, fix regime-dependent
Per-update diagnostics now record mean engagement advantage by action group
(`adv_item` / `adv_meta` in PPOTrainer.diagnostics). At lr 1e-3 (B1/B2,
seed 1), the zero-reward meta group carries systematically positive
advantage (+0.02…+0.07) while items sit at ~0, throughout the argmax basin
— the bootstrapped value of post-recovery states leaks into meta-action
advantages, as hypothesised in Addendum 3.
The candidate fix (groupwise advantage normalisation, opt-in flag
`adv_groupwise`, default OFF) rescues B1 at lr 1e-3 (3-seed screen: test
engagement 0.72–0.99, collapse 0/3 vs 0.38 mean and 2/3 collapse baseline).
At the adopted lr 2e-3 operating point, a 5-seed × B1–B5 confirmation
(groupwise_confirm.json) shows it is **neutral**: paired best-engagement
diffs are mixed, means within noise, and final engagement slightly worse on
B4/B5 (0.73 vs 0.87; 0.67 vs 0.76). Higher lr already shortens basin escape,
removing the headroom the fix exploited. **Not adopted as default**; kept as
a documented ablation for low-lr regimes.

### Trust-floor checkpoint selection — works as a selectable operating point
Implemented as an opt-in rule in `select_checkpoint` (default rule byte-for-
byte unchanged): among feasible checkpoints, require validation trust ≥ a
frozen floor AND validation engagement ≥ 0.5 × max feasible engagement
(anti-inactivity guard); if none qualify, fall back to the standard rule
and flag `trust_floor_met=False` — the floor is never silently relaxed.
Floors were frozen from the heuristic's validation trust (B1 0.216, B2/B5
0.141) before any test evaluation. Results (trust_floor.json, PPO lr 2e-3,
5 seeds, identical training to lr_confirm):
- B1: floor met 0/5 — active B1 checkpoints never reach heuristic-level
  validation trust; selection identical to standard.
- B2: met 3/5; test trust 0.23 vs 0.12, engagement 0.79 vs 0.92.
- B5: met 2/5; test trust 0.17 vs 0.08, engagement 0.71 vs 0.82.
So the floor buys roughly double the trust for ~12–15% engagement where it
binds, without pause-farming (the guard holds). Adopted as an **opt-in
selection option**, not the default: it is a Pareto lever for the user, not
a free improvement.

### Statistical hardening (stats.json, scripts/stat_hardening.py)
Paired per-seed comparisons with bootstrap 95% CIs and Holm correction
across four families (lr effect, groupwise, trust-floor, constrained-vs-PPO).
At n=5, Wilcoxon cannot reach two-sided p<0.05 (minimum 0.0625), so CIs are
the primary evidence: only the B1 lr effect (mean diff +0.74, CI
[+0.46, +0.98]) excludes zero. The lr adoption rests on the conjunction of
consistent direction, zero collapse in 25/25 runs, and tighter variance —
not on any single test. Trust-floor trust gains (+0.10…+0.12) have CIs
touching zero; treat as indicative until seed counts grow.

### Dashboard surfacing
`/mosaic/research-summary` now includes a `policy_benchmark` section (36
aggregated operating-point rows from all frozen artefacts plus the stats
families), rendered in the frontend as the "RL policy operating points"
table. No mock data; rows disappear if artefacts are absent.

### What remains open
- A trust mechanism that binds without inactivity: the trust-degradation
  budget (L) is slack at every confirmed operating point, and budget
  tightening buys trust only through pause-farming (Addendum 3). Candidates
  (selection-side trust floor; a binding L budget set from validation cost
  distributions) each need their own frozen confirmation before adoption.
- Multiple-comparison correction across the growing matrix of operating
  points; several cells remain 5-seed and indicative, not definitive.
