# KuaiRand-27K replay environment

`KuaiRandEnv` ([environment/kuairand_env.py](/Users/meharkapoor7/MOSAIC/environment/kuairand_env.py)) drives MOSAIC from real KuaiRand-27K logs instead of synthetic generation, on the identical interface as `MosaicEnv` (same `OBS_SIZE`, `N_ACTIONS`, action masks, reward/cost vectors), so baselines, PPO and `benchmark.summarize` run unchanged.

## What is real, what is proxy

| MOSAIC quantity | KuaiRand source | Status |
|---|---|---|
| User sampled per episode | real `user_id` from random log | real |
| Catalogue (24 items) | user's logged videos + other random-log videos | real |
| Click / watch / like / hate on a hit | observed row of (user, video) | real |
| Outcome on a miss | empirical random-log rates (per-video click, bucket-match click, clicked-watch distribution) | empirical, `info["source"]="empirical"` |
| `pref0` | user's clicked-bucket distribution | empirical |
| Content quality / habit / manip / novelty | per-video watch ratio / long-view rate / hate rate / inverse popularity | proxies |
| Topic relevance | primary tag, `tag % 6` buckets | arbitrary fixed partition |
| edu, wellbeing sensitivities | unobserved: edu = 0.5; sensitivities are deterministic activity proxies | simulator-side |

Replay uses only the random-exposure log (`is_rand=1`, 1.19M rows, 27,285 users, 7,583 videos): uniformly exposed items make observed outcomes unconfounded by the production recommender. The standard logs (~23GB) encode that recommender (click 34.7% vs 17.6% random in samples) and are not replayed; every step records `info["source"]` as `replay`, `empirical`, or `meta` so hit rates are auditable.

## Run

```bash
python scripts/run_kuairand.py 20   # baselines: replay vs synthetic, same scenario
# -> experiments/kuairand/results.json ; derived tag cache in KuaiRand-27K/derived/
```

First run builds a small tag cache (video pool is ids 0–7582, so only the head of the sorted basic-features file is scanned). Tests use tiny fixtures and never touch the full dataset: [tests/test_kuairand.py](/Users/meharkapoor7/MOSAIC/tests/test_kuairand.py).

## Limits

Wellbeing latents (fatigue/trust/satisfaction/habit) still evolve through the simulator's bounded update forms — KuaiRand has no wellbeing ground truth, so this validates engagement behaviour against real data, not the wellbeing proxies themselves. Tag buckets are partitions, not MOSAIC's named topics. The full standard logs and video-statistic files are not loaded by the replay path.
