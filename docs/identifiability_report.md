# MOSAIC — Preference Identifiability Report

Protocol: independent seed namespace 7000; forced-exposure episodes to 96
steps (termination flag ignored — measures information vs exposure; the
behavioural cost of that exposure is reported, not hidden). Frozen
comparators: passive 6-particle, tracking 12-particle, Dirichlet v2.
Artefacts: experiments/identifiability/summary.json.

## Exp 1 — Horizon: more exposure does not yield better preference estimates
Preference MAE at steps 6/12/24/48/96 (passive heuristic driver, B2):
baseline 0.38/0.37/0.37/0.37/0.40 · tracking 0.42/0.46/0.44/0.46/0.51 ·
v2 0.37/0.40/0.44/0.47/0.48. Information gained per interaction is ~0 for the
baseline and NEGATIVE for tracking/v2 after step 12. Three mechanisms, all
visible in the setup: (1) the target moves — latent preferences are reinforced
toward consumed items, so later "truth" is partly created by exposure itself;
(2) feedback dries up — fatigue saturates towards 1 in forced episodes and
suppresses click probability, so late interactions carry little signal;
(3) particle beliefs converge (coverage below) and stop tracking the moving target.
Conclusion: under MOSAIC's dynamics, preference estimation is reliable (such
as it is) within the first ~12–24 interactions; longer episodes buy cost
(trust loss 0.75, fatigue ~0.8–1.0 over 96 forced steps) without information.

## Exp 2 — Active probing does not beat exploitation here
At 24 steps: exploitative tracking controller MAE 0.400, engagement 4.78;
active probing (max particle disagreement under the 0.7 relevance floor)
MAE 0.483, engagement 4.13; passive heuristic MAE 0.444, engagement 4.97.
Probing pays a real engagement cost and gains nothing: particle disagreement
in this filter measures particle diversity noise, not information about the
user's true preference — the particles disagree most where none of them has
signal. A disagreement-based acquisition function is only as good as the
posterior it queries, and this posterior is the weak link (Exp 3).

## Exp 3 — What is and is not recoverable
Per-topic MAE (tracking): 0.09–0.22 across topics; dominant-topic accuracy
0.40 (above chance, far from reliable); exposure–error Spearman rho = 0.07
(p = 0.59) — how much a topic was shown does NOT predict how well it is
recovered in aggregate, because simplex normalisation lets learning one topic
constrain the rest while unexposed topics remain prior-dominated.
Calibration (proper intervals; Dirichlet std for v2): v2 coverage 0.87 -> 0.68
over the horizon — the least miscalibrated; particle filters collapse from
0.57/0.70 to 0.17/0.23 by step 96, i.e. they become confident and wrong as
preferences move. Fundamentally ambiguous from this observation process:
preferences over never-recommended topics, and any preference component that
only expresses itself through clicks once fatigue suppresses clicking.

## Bottom line for MOSAIC
Preference identifiability — not controller design — is the ceiling, and it
binds early: the identifiable content is largely extracted in the first
~12–24 interactions, after which both information and calibration degrade.
Active probing should not be pursued with particle-disagreement acquisition
until the posterior itself is fixed; a model-based expected-information
measure (predicted click-entropy reduction under the response model) is the
principled alternative, untested here and stated as such.
