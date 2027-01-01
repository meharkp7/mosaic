"""Off-policy evaluation on KuaiRand random log.

Candidate set per user = videos actually shown to them under uniform random
exposure, so the logging propensity of the shown video within that set is
1/|shown_u| by design. Policies pick one video from that set; estimators:
  IPS   : mean[ 1{a_logged = pi(u)} * r / p ]
  SNIPS : self-normalised IPS
  DM    : direct method -- reward model r_hat(video, match) from per-video
          smoothed watch*click and bucket-match rates
  DR    : doubly robust combination
Reward r = watch_ratio * click. Policies are deterministic scorers, so this
is a clean rerun with known propensities (no estimated-propensity confound).
"""
from __future__ import annotations
import numpy as np
from environment.kuairand import KuaiRandData


def _scores(data: KuaiRandData, uid: int, vids: list[int], policy: str) -> np.ndarray:
    top = int(np.argmax(data.user_params(uid).pref0))
    out = []
    for v in vids:
        it = data.content_item(v)
        match = float(int(np.argmax(it.relevance)) == top)
        if policy == "match_quality":
            s = match * 2 + it.quality - 0.5 * it.manip
        elif policy == "quality_only":
            s = it.quality
        elif policy == "wellbeing":  # quality penalised by manip/habit proxies
            s = it.quality - it.manip - 0.5 * it.habit + 0.3 * match
        elif policy == "popularity":
            s = -it.novelty
        else:
            raise ValueError(policy)
        out.append(s)
    return np.array(out)


def evaluate_policies_ope(data: KuaiRandData, policies=("match_quality", "quality_only", "wellbeing", "popularity"),
                          split="test", max_users=800, seed=0) -> dict:
    rng = np.random.default_rng(seed)
    users = data.split_user_ids(split)
    if len(users) > max_users:
        users = rng.choice(users, max_users, replace=False)
    # logged rows grouped per user (shown set, logged action = each row itself)
    results = {}
    for pol in policies:
        ips_terms, snips_w, dm_terms, dr_terms, n_users_used = [], [], [], [], 0
        for uid in users:
            hist = list(dict.fromkeys(data.user_history.get(int(uid), [])))
            if len(hist) < 5: continue
            pick = hist[int(np.argmax(_scores(data, int(uid), hist, pol)))]
            p = 1.0 / len(hist)
            # one logged action per user: their first shown video (uniform by design)
            a_logged = hist[0]
            r_logged = float(np.mean([r["watch"] * r["click"] for r in data.replay.get((int(uid), a_logged), [])]))
            dm_pick = float(data.video_agg.loc[pick, "quality"] * data.video_agg.loc[pick, "click_rate"]) if pick in data.video_agg.index else 0.02
            hit = float(a_logged == pick)
            ips_terms.append(hit * r_logged / p); snips_w.append(hit / p)
            dm_terms.append(dm_pick)
            dr_terms.append(dm_pick + hit * (r_logged - dm_pick) / p)
            n_users_used += 1
        # DR per-user terms are NOT clipped (clipping them biases DR toward
        # DM when hits are rare, since a hit term is ~r/p). Only final
        # estimates are clipped to the reward range [0,1] -- an unclipped
        # popularity DR of -0.005 for a non-negative reward was observed.
        # Bootstrap CIs (also clipped) expose the remaining variance.
        dr_arr = np.array(dr_terms) if dr_terms else np.array([0.0])
        boot = [float(np.mean(rng.choice(dr_arr, len(dr_arr), replace=True))) for _ in range(200)] if len(dr_arr) > 2 else [float(dr_arr.mean())] * 2
        clip01 = lambda x: float(np.clip(x, 0.0, 1.0))
        results[pol] = {"ips": clip01(np.mean(ips_terms)) if ips_terms else 0.0,
                        "snips": clip01(np.sum(ips_terms) / max(np.sum(snips_w), 1e-9)),
                        "dm": clip01(np.mean(dm_terms)) if dm_terms else 0.0,
                        "dr": clip01(dr_arr.mean()),
                        "dr_ci95": [clip01(np.quantile(boot, .025)), clip01(np.quantile(boot, .975))],
                        "n_users_used": n_users_used}
    return {"split": split, "n_users": int(len(users)), "reward": "watch_ratio*click",
            "propensity": "1/|shown_u| (uniform random exposure)", "policies": results}
