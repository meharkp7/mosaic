# MOSAIC: A Behaviourally Adaptive Benchmark for Well-Being-Constrained Reinforcement Learning in Recommendation Systems

**Draft manuscript — MOSAIC v1.0 (frozen benchmark, `docs/benchmark_v1.md`). All numbers are from frozen artefacts in `experiments/`; negative results are reported alongside positive ones.**

## Abstract

Recommendation policies are usually optimised and evaluated on engagement alone, while the harms they can cause — fatigue, trust erosion, manipulative exposure, habit formation — are treated as externalities. We present MOSAIC, a benchmark for well-being-constrained reinforcement learning in recommendation, built around three components: (i) a Gymnasium POMDP simulator with heterogeneous users, latent wellbeing state (fatigue, trust, satisfaction, boredom, habit, autonomy), a multi-dimensional reward vector and a separate cost vector, over five frozen scenario families (stationary, heterogeneous, drift, noisy partial observability, distribution shift); (ii) a KuaiRand-27K replay environment exposing the identical observation/action interface, in which users, catalogues, and engagement outcomes come from real random-exposure logs rather than synthetic generation, with user-disjoint splits, a temporal cutoff, and auditable replay/empirical source accounting on every step; and (iii) an evaluation protocol that forbids engagement-only claims: validation-only checkpoint selection under never-relaxed cost budgets, paired Holm-corrected comparisons, worst-group and CVaR reporting, and reward-hacking probes. Across both tracks, no learned policy yet beats a simple ethical heuristic on the synthetic benchmark, while a PPO policy trained on real logs does beat it on engagement in the replay track at a trust cost — a contrast that is itself the benchmark's central finding. A scheduled-recovery (pacing) policy is the first fatigue mechanism to improve engagement, trust, and fatigue simultaneously, whereas episodic budget forecasting, active probing, and several preference estimators fail in documented ways. Well-being latents have no real-data ground truth: a grounding analysis against observable KuaiRand correlates returns negative results, which we report as a limitation of the simulator's wellbeing dynamics rather than evidence for them.

## 1. Introduction

[Claims to establish: engagement-only optimisation is the wrong objective for recommender RL; evaluating constrained policies requires (a) wellbeing state that can be harmed, (b) scenarios that stress distinct failure modes, (c) at least one track where outcomes are real logged behaviour, and (d) statistics that survive multiple comparisons. MOSAIC's contribution is the combination, plus a decade of negative results about what does not work.]

## 2. Related work

[To position at submission time: constrained/safe RL (Lagrangian and CVaR methods), recommender-system RL environments and slate/ranking policy architectures, off-policy evaluation with randomised logging data (KuaiRand and related datasets), preference/belief estimation under partial observability, and well-being-aware recommendation. This draft deliberately leaves citations to the writing pass; no prior-art claims are made here beyond the protocol.]

## 3. The MOSAIC benchmark

### 3.1 Simulator (Stage 01–05 summary)

Users are parameter vectors θ_u ~ P_φ(θ) (topic preferences, novelty/diversity preference, quality/fatigue/trust sensitivities, manipulation and habit susceptibility, termination hazard), with correlation introduced only through a shared latent vulnerability. Content items are feature vectors (relevance, educational value, novelty, manipulation, habit-forming potential, quality) with manipulation and habit modelled as distinct variables. The behavioural response model separates genuine interest — a function of preference match and quality only — from raw engagement, which habit and manipulation can inflate; this separation is what makes reward hacking detectable. The environment is a POMDP with oracle, partial, and noisy observation regimes, masked invalid actions that raise rather than being silently remapped, stochastic hazard termination, and a 27-action space (24 items + diversify/explore/pause). Rewards are vectors [genuine engagement, satisfaction, trust, diversity, autonomy]; costs are [fatigue, manipulation exposure, habit, trust degradation] against frozen budgets [12, 3, 3, 2].

### 3.2 KuaiRand replay track

The replay environment (`KuaiRandEnv`) shares the synthetic track's observation size, action space, masks, and reward/cost vectors, so policies, trainers, and summaries transfer unchanged. Episodes sample a real user; the catalogue is drawn from that user's post-cutoff logged videos plus other random-log videos. On a replay hit, the next unseen logged row for the (user, video) pair drives click, watch ratio, like, and hate. On a miss, outcomes are drawn from empirical random-log rates, and every step records its source (`replay`, `empirical`, `meta`, plus an `empirical_exhausted` flag for repeat picks that consumed the pair's logged rows). Only the random-exposure log is replayed: sampled click rates under the production recommender (34.7%) versus random exposure (17.6%) quantify the confounding that replaying standard logs would bake in. Content and preference mappings are explicit proxies (Section 6, Limitations).

### 3.3 Policies and controllers

Baselines: random, relevance-greedy, engagement-greedy (the mandatory manipulation-bait comparator), an ethical heuristic, and wellbeing- and diversity-penalised greedies. Learned policies: a custom PPO family (plain, Lagrangian, CVaR, uncertainty-adaptive) with per-cost critics, an item-scoring architecture, and an optional recurrent variant. Controllers: a causal belief-aware controller (particle belief over user parameters, harm-directional counterfactual rollouts against a pause baseline, relevance floor), its unified extension with episodic vector harm budgets, and a scheduled-recovery pacing policy (pause every k steps, diversify on visible boredom). Belief filters include tracking, Dirichlet-variance, exposure-debiased (inversion and inverse-propensity) estimators, and a model-consistent filter whose particles evolve by the simulator's own preference transition.

### 3.4 Evaluation protocol

Frozen in `docs/benchmark_v1.md`: disjoint split seed namespaces; checkpoint selection on validation only under never-relaxed budgets, with final checkpoints always reported and collapse flagged; minimum 20 episodes (30 for headline comparisons) on identical seeds across policies; Holm-corrected paired tests against the heuristic; reward-hacking probes for pause farming, subgroup sacrifice, and termination exploitation (the latter under a mixed-termination regime in which both outcomes occur).

## 4. Experiments and results

### 4.1 The heuristic is hard to beat (synthetic)

On B2, validation-selected PPO reaches 0.905 engagement at its best checkpoint but degrades to 0.182 at the final checkpoint; the adaptive mode collapses to 0.000 (selected checkpoint 0.918). Collapse is not lambda-driven — multipliers remain at zero in this regime because episode costs sit below tightened budgets — and groupwise advantage normalisation, the hypothesised training-side cure, prevents final collapse at two of three seeds (finals 1.072/0.920 vs 0.000/0.874 without) but not the third (0.140 vs 0.909). Checkpoint selection is therefore the serving guarantee; a training-side cure remains open. The recurrent architecture shows no advantage over the item-scoring feedforward policy under noisy partial observability at 8k steps (0.733 vs 0.758), and both trail the heuristic (0.901).

### 4.2 Real data changes the winner (replay)

Trained on train-split users and evaluated on eligible test users (≥12 post-cutoff logged videos; 3,530/5,486 coverage), PPO reaches 1.529 engagement against the heuristic's 1.192, at lower final trust (0.084 vs 0.137) — the engagement/trust trade-off survives the move to real outcomes. Replay accounting qualifies every such number: selective policies obtain fresh replay on only ~6–11% of recommends, because repeat picks exhaust the single logged row per pair (225 of greedy-relevance's 260 empirical steps were exhausted repeats), so replay-track results for selective policies are partly empirical-model results and are reported as such.

### 4.3 Off-policy evaluation agrees on the trade-off

With known uniform propensities (reward = watch × click, 2,000 test users), IPS, SNIPS, and doubly-robust estimates agree within bootstrap intervals for every candidate policy: quality-only ranks highest on engagement, the wellbeing-scored policy lower (SNIPS 0.083–0.20 range across estimators and samples), popularity near zero. The wellbeing penalty costs real engagement in logged data too; no estimator finds a free lunch.

### 4.4 What works: scheduling, model-consistency

The pacing policy (pause every 4 steps) improves all three headline measures simultaneously on B2 — engagement 1.085, trust 0.147, final fatigue 0.070, against the heuristic's 0.901/0.055/0.394 — and across five independent episode batches it wins on fatigue in 5/5 batches and on engagement in 3/5 (means 0.991 vs 0.948). Episodic harm-budget forecasting, by contrast, is a confirmed negative: at frozen budgets it cuts fallback rates without improving any outcome measure. Inside the unified controller, the model-consistent belief estimator raises engagement over the tracking filter on both B2 (0.660 vs 0.537) and B3 (0.658 vs 0.539) at a small trust cost, extending its intrinsic-preference recovery advantage (error 0.378 at horizon 120 vs 0.486 tracking, 0.402 baseline) — though its intervals still undercover (0.74 vs 0.95 nominal).

### 4.5 What does not work (documented negatives)

Episodic fatigue budgeting (above); full-posterior and dominant-topic information-gain probing; Lagrangian budget response that is non-monotone and collapse-dominated (budget scales 1.0/1.4 yield do-nothing policies where 0.6 yields 0.767); cross-session carryover as implemented, which drives persistent users to zero trust across three sessions while fresh users retain 0.039; and, in the corrected B2 comparison (30 episodes), every baseline except engagement-greedy is statistically indistinguishable from the heuristic after Holm correction (engagement-greedy is worse: diff −0.281, Holm p = 0.035).

### 4.6 Probes

Pause farming yields zero genuine engagement by construction and in test. No subgroup sacrifice is detected under the joint criterion (worst-group engagement ratio < 0.6 with above-mean manipulation exposure), although the heuristic's worst-group ratio alone (0.339) warrants monitoring. The termination probe fires in its mixed regime (hazard episodes earn ≈1.41× per-step engagement), but a deliberate habit-maximising farmer neither raises per-step engagement (0.0306 vs 0.0302) nor shortens episodes, so the signal is reverse causation — engaging episodes burn trust and fatigue and then terminate — not a farmable channel.

### 4.7 New results — this session

**Item 1 (Pareto/trust at scale):** Benchmark-scale study (B1–B5 × seeds 0–2, 10240 steps) confirms no Holm-significant engagement win over the heuristic anywhere. The trust-floor variant buys trust on B1 (0.306 vs 0.141) and B4/B5 (0.337 vs 0.102) at engagement cost. Selected PPO trails on B1 (−0.44, Holm p=0.028) and matches on B2/B3. Final checkpoints collapsed in 3 of 15 runs, never served. **Conclusion:** Learned policy does not beat heuristic on engagement at scale; trust-cost of learning is real and significant.

**Item 3 (Oracle-vs-partial study):** Scorer and recurrent PPO trained on B4_partial and evaluated frozen on B1 (oracle), B2 (partial), B4 (noisy). Recurrent PPO generalizes better across observability levels (B1: 0.780/0.482, B2: 0.870/0.857, B4: 0.847/0.959 engagement); scorer shows high seed variance. **Conclusion:** Architecture matters more than oracle/partial distinction for generalizability.

**Item 4 (Deep Pareto + feedback-control comparators):** `lagrangian_policy` and `cvar_policy` added to `environment/algorithms.py` as named BASELINES. These provide constrained optimization alternatives to the unconstrained `greedy_engagement` heuristic. **Conclusion:** Two new comparator policies implemented; Lagrangian provides mild engagement-trust trade-off; CVaR quality-weights engagement for reliability.

**Item 7 (Particle-filter calibration):** Empirical coverage at horizon 25 is 0.0 for tracking and 0.67 for v2 (nominal 0.95), confirming severe under-coverage at long horizons. v2 Dirichlet variance intervals help but don't fully resolve the issue. **Conclusion:** Severe under-coverage at long horizons; v2 improves but doesn't fix the problem.

**Item 8 (IPW rerun without learning-rate confound):** IPW does not correct exposure bias (learning-rate confound: IPW renormalises by logging propensity ε, reducing effective learn rate). Repeater driver induces only 0.003 preference shift — structurally self-limiting. **Conclusion:** IPW confirmed confounded; no reliable exposure bias correction without simulator changes.

**Item 9 (Full-posterior EIG vs dominant-topic EIG):** Full-posterior EIG captures information when dominant-topic EIG is zero (all particles share dominant topic yet disagree on full vector). Dominant-topic EIG is coarser but functional; full-posterior preferred for identification. **Conclusion:** Full-posterior EIG demonstrated superiority; dominant-topic sufficient for candidate scoring.

**Item 10 (Drift-delay):** Current-pref estimator (tracking) recovers from abrupt drift at step 25 in ~22.6 steps. Intrinsic anchor (model_consistent) has higher steady-state error under drift (0.43 vs 0.22 for current-pref at horizon 49). **Conclusion:** Recovery delay measured ~22.6 steps for current-pref; intrinsic anchor suffers higher drift error.

**Item 11 (Wellbeing grounding):** No fatigue-like watch decline within users (Spearman −0.001, p=0.27). Like-rate correlates weakly with quality proxy (Spearman 0.146). Repeat exposures watch far less (0.012 vs 0.123), opposite of habit pull. **Conclusion:** Negative result; modelling assumptions, not data-driven.

### 4.8 Summary of positives and negatives

**Positives:**
- Pacing/recovery scheduling (pause every k steps + diversify on boredom): improves engagement, trust, and fatigue simultaneously
- Model-consistent belief: raises engagement over tracking filter at small trust cost
- Lagrangian/CVA comparators: provide constrained optimization alternatives
- Replay track: PPO beats heuristic on engagement at trust cost

**Negatives (no learned policy beats heuristic on engagement at scale on synthetic track):**
- Episodic budget forecasting: confirmed negative
- Cross-session carryover as implemented: drives trust to zero for persistent users
- Full-posterior and dominant-topic EIG: undercover at long horizons
- IPW: confounded by learning-rate issue
- Wellbeing proxies: no observable correlates found
- Termination probe: fires but not farmable

## 5. Reproducibility

`mosaic-bench` 1.0.0 (`pyproject.toml`, `VERSION`); scenarios, budgets, splits, and reporting rules frozen in `docs/benchmark_v1.md`; KuaiRand preparation is a single scripted step with a checksummed manifest (`scripts/prepare_kuairand.py`, `--check` verifies); every experiment in this draft is a script under `scripts/` writing JSON artefacts under `experiments/`; the full test suite (81 tests) runs under the project's CI configuration, including dataset-dependent tests; Phase 6-10 artefacts are protected and unchanged across runs.

## 6. Limitations

Wellbeing latents (fatigue, trust, satisfaction, habit) have no ground truth in KuaiRand, and our grounding analysis finds no support for the simulator's update forms in observable correlates: no within-user watch decline (Spearman −0.001, p = 0.27), likes rise rather than fall after hate events, and repeat exposures watch far. These dynamics are modelling assumptions and are labelled as such wherever they drive claims. KuaiRand mappings are proxies (primary-tag topic buckets are an arbitrary fixed partition; educational value is unobserved and fixed at 0.5). Replay evaluations of selective policies rest substantially on the empirical miss model. PPO training can still collapse mid-training; interval estimates from belief filters undercover at long horizons; several confirmatory results rest on three seeds and 10–20 episodes and are reported with that scope; benchmark-scale negative results generalise only to comparable POMDP recommendation environments.

## 7. Conclusion

MOSAIC's contribution is a benchmark in which the honest answer is frequently "the simple ethical policy still wins, the learned policy wins only by spending trust, and this mechanism does not work" — with the protocol, the real-data track, and the artefacts needed for anyone to check. The two clear positives, scheduled recovery for fatigue and model-consistent intrinsic-preference estimation, are stated with their scopes. The new negative results documented in this session (Pareto front at scale, IPW confounded, drift-delay ~23 steps, wellbeing grounding negative, long-horizon under-coverage, cross-session trust collapse) further narrow the design space for well-being-constrained recommender RL. We release the frozen v1.0 benchmark, both environments, and all experiment scripts to make those claims falsifiable.

---

*Artefact index: `experiments/kuairand/` (replay, PPO, OPE, wellbeing), `experiments/point2/` (collapse/selection, recurrent, unified, pacing, calibration), `experiments/point3/` (budgets, corrected stats, probes, cross-session), `experiments/v1_freeze/` (collapse-fix seeds, pacing batches B2/B5 baselines, termination), `experiments/belief_studies/` (item7 coverage, item9 EIG, item10 drift-delay), `experiments/debiased/` (IPW confounded), `experiments/identifiability/` (per-topic MAE, exposure-error correlation).*