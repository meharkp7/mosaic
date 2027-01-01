"""Wellbeing-proxy grounding: do MOSAIC's latent dynamics have observable
correlates in KuaiRand? Tests (random log, chronological per user):
  fatigue-like : watch_ratio vs position in user's sequence (decline?)
  trust-like   : hate rate vs video manip proxy is circular, so instead
                 like-rate after hate exposure vs before (within user)
  satisfaction : per-video like rate vs quality proxy (watch ratio)
  habit-like   : repeat-video share vs later watch_ratio (repetition pull)
No wellbeing ground truth exists in KuaiRand; these are correlates only.
"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd
from scipy import stats
from environment.kuairand import KuaiRandData, DEFAULT_ROOT

def main():
    data = KuaiRandData(os.environ.get("KUAIRAND_ROOT", DEFAULT_ROOT))
    logs = data.logs.sort_values(["user_id", "time_ms"]).copy()
    logs["pos_frac"] = logs.groupby("user_id").cumcount() / logs.groupby("user_id")["video_id"].transform("count").clip(lower=1)
    out = {}
    # fatigue-like decline: early vs late watch within user (users with >=20 rows)
    g = logs.groupby("user_id").filter(lambda x: len(x) >= 20)
    early = g[g.pos_frac < 0.25].groupby("user_id").watch_ratio.mean()
    late = g[g.pos_frac > 0.75].groupby("user_id").watch_ratio.mean()
    both = pd.concat([early.rename("early"), late.rename("late")], axis=1).dropna()
    out["watch_early_mean"] = float(both.early.mean()); out["watch_late_mean"] = float(both.late.mean())
    out["watch_decline_corr"] = float(stats.spearmanr(g.pos_frac, g.watch_ratio).statistic)
    out["watch_decline_paired_t_p"] = float(stats.ttest_rel(both.early, both.late).pvalue) if len(both) > 5 else None
    out["n_users_long"] = int(len(both))
    # satisfaction correlate: video like rate vs quality proxy
    agg = data.video_agg
    out["like_vs_quality_spearman"] = float(stats.spearmanr(agg.like_rate, agg.quality).statistic)
    out["hate_vs_manip_proxy_spearman_note"] = "manip proxy is built from hate rate; not tested (circular)"
    # habit-like: repeat exposure watch uplift
    logs["seen_before"] = logs.groupby(["user_id", "video_id"]).cumcount() > 0
    out["watch_first_exposure"] = float(logs.loc[~logs.seen_before, "watch_ratio"].mean())
    out["watch_repeat_exposure"] = float(logs.loc[logs.seen_before, "watch_ratio"].mean())
    out["click_first_exposure"] = float(logs.loc[~logs.seen_before, "is_click"].mean())
    out["click_repeat_exposure"] = float(logs.loc[logs.seen_before, "is_click"].mean())
    # trust-like: like rate in 5 rows after a hate vs baseline
    logs["hate_prev5"] = logs.groupby("user_id")["is_hate"].transform(lambda s: s.rolling(5, min_periods=1).sum().shift(1).fillna(0)) > 0
    out["like_after_hate"] = float(logs.loc[logs.hate_prev5, "is_like"].mean())
    out["like_no_recent_hate"] = float(logs.loc[~logs.hate_prev5, "is_like"].mean())
    os.makedirs("experiments/kuairand", exist_ok=True)
    json.dump(out, open("experiments/kuairand/wellbeing_grounding.json", "w"), indent=2, default=float)
    print(json.dumps(out, indent=2, default=float))
    print("wrote experiments/kuairand/wellbeing_grounding.json")

if __name__ == "__main__":
    main()
