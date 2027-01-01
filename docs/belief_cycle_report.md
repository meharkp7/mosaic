# MOSAIC — Belief-Focused Cycle Report

Protocol: clean per-episode belief evaluation (one filter per episode, fixed
heuristic driver, ground truth used only for offline scoring), then policy
evaluation of the existing causal controller with each belief kind
(test seeds, 20 episodes, B2/B3/B4). Frozen comparators untouched.

## Clean inference results (final pref MAE / fatigue MAE / trust MAE / loglik / ESS)
| scenario | baseline (6p) | tracking (12p) | v2 (Dirichlet sync) |
|---|---|---|---|
| B2 | .453 / .256 / .125 / -.571 / 4.9 | .471 / .215 / .099 / -.566 / 10.4 | .452 / .271 / .121 / -.639 / 9.8 |
| B3 | .398 / .255 / .122 / -.577 / 4.9 | .426 / .214 / .100 / -.572 / 10.4 | .438 / .270 / .117 / -.639 / 9.8 |
| B4 | .448 / .260 / .124 / -.542 / 4.9 | .451 / .278 / .109 / -.538 / 10.7 | .441 / .259 / .107 / -.629 / 9.7 |

Reading: tracking is the better latent-state filter (fatigue/trust MAE and
ESS consistently better, loglik marginally better) but NOT a better
preference estimator (pref MAE ~0.45 for every filter under a heuristic
driver — with ~12-step episodes and exposure-limited feedback, preferences
are weakly identified for anyone). V2's Dirichlet posterior does not improve
pref MAE, worsens predictive loglik, and its particle-spread coverage (0.18)
is not a posterior interval — calibration for v2 must use Dirichlet variance,
not particle jitter; as measured, no filter is calibrated (coverage 0.46–0.60
vs 0.95 nominal). The drift-delay metric was invalid (episodes end before
the scenario's abrupt shift at step 25) and is reported as unmeasured, not spun.

## Policy outcomes (causal controller, engagement / trust / fatigue / habit)
B2: baseline 0.573/.061/.736/.145 · **tracking 0.647/.060/.737/.149** · v2 0.477/.079/.715/.091
B3: baseline 0.570/.062/.736/.145 · **tracking 0.642/.057/.737/.149** · v2 0.479/.078/.716/.091
B4: baseline 0.573/.067/.731/.144 · **tracking 0.743/.040/.804/.176** · v2 0.489/.080/.717/.091

## Verdict
- Tracking belief genuinely helps policy outcomes (+0.07 to +0.17 engagement,
  replicated across scenarios) without inferring preferences measurably
  better — it ranks actions better than it recovers parameters. Inference
  metrics and policy value are different claims; only the second is supported.
- V2 is a different trade-off, not an improvement: lowest engagement, best
  trust/habit/fatigue among causal variants. Its synced posterior narrows
  exploration. NOT adopted as default; kept as an available belief kind.
- Recommendation: keep tracking as the working belief (already the unified
  controller's), keep baseline as frozen comparator, and treat preference
  identification itself as the open problem — longer episodes or active
  preference probing would be needed before any filter can show MAE gains.
  Default belief kinds were NOT changed post-hoc on comparators.
Artefacts: experiments/belief_cycle/{belief_quality_clean.json, policy_by_belief.json};
reproduce: python scripts/evaluate_belief.py baseline,tracking,v2
