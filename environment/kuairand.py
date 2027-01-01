"""KuaiRand-27K data layer: real logs -> MOSAIC types.

Replay source is the *random-exposure* log (``is_rand=1``): items there were
shown uniformly at random, so observed clicks/watches are not confounded by
the production recommender. The standard logs are deliberately NOT used for
replay (they encode the logging policy; their click rate is ~2x the random
log's). They remain available for bias comparisons.

Mappings real -> MOSAIC (all proxies, honestly labelled):
  topic bucket   : primary tag of the video, ``tag % K`` (K=6 arbitrary but
                   fixed partition; matching dynamics are empirical even
                   though bucket semantics are not MOSAIC's named topics)
  pref0          : user's empirical clicked-bucket distribution in the
                   random log, smoothed toward the global distribution
  quality        : per-video smoothed mean watch ratio (play/duration)
  habit proxy    : per-video long_view rate (rescaled)
  manip proxy    : per-video is_hate rate (rescaled; no report signal in logs)
  novelty        : inverse log popularity in the random log
  edu            : UNOBSERVED in KuaiRand -> neutral 0.5
UserParams wellbeing sensitivities have no direct KuaiRand counterpart;
they are deterministic proxies of activity/engagement statistics (see
``user_params_from_history``) and stay simulator-side, while the engagement
signals that drive them at step time are observed, not synthesised.
"""
from __future__ import annotations
import os
import numpy as np
import pandas as pd
from environment.types import UserParams, ContentItem, K, clip01

DEFAULT_ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                            "KuaiRand-27K")
LOG_COLUMNS = ["user_id", "video_id", "date", "time_ms", "is_click", "is_like", "is_follow",
               "is_comment", "is_forward", "is_hate", "long_view",
               "play_time_ms", "duration_ms"]
SPLITS = ("train", "val", "test")


def user_split(user_id: int) -> str:
    """Deterministic user-disjoint split (hash of user_id; no leakage by
    construction -- a user is in exactly one split everywhere)."""
    import hashlib
    h = int(hashlib.md5(f"kuairand-{int(user_id)}".encode()).hexdigest(), 16) % 10
    return "train" if h < 6 else ("val" if h < 8 else "test")


def primary_tag(tag) -> int:
    """Tags arrive as int-like or comma lists ('39,68'); primary = first."""
    try:
        return int(str(tag).split(",")[0])
    except (ValueError, TypeError):
        return 0


def bucket_of(tag, video_id: int = 0) -> int:
    return primary_tag(tag) % K if tag is not None and str(tag) != "nan" else int(video_id) % K


class KuaiRandData:
    """Loads the random log + user features + (cached) video tags once and
    exposes replay indices and empirical aggregates. ``root`` is the
    KuaiRand-27K directory; tests pass a tiny fixture directory instead."""

    def __init__(self, root: str = DEFAULT_ROOT, load_tags: bool = True):
        self.root = root
        data = os.path.join(root, "data")
        self.logs = pd.read_csv(os.path.join(data, "log_random_4_22_to_5_08_27k.csv"),
                                usecols=lambda c: c in LOG_COLUMNS)
        if "date" not in self.logs: self.logs["date"] = 20220422
        if "time_ms" not in self.logs: self.logs["time_ms"] = 0
        self.logs["watch_ratio"] = (self.logs.play_time_ms /
                                    self.logs.duration_ms.replace(0, np.nan)).clip(0, 1).fillna(0.0)
        self.users = pd.read_csv(os.path.join(data, "user_features_27k.csv")).set_index("user_id")
        self.tags: dict[int, int] = {}
        if load_tags:
            self.tags = self._load_tags(set(self.logs.video_id.unique()))
        self._build_indices()

    # ---------- loading helpers ----------
    def _load_tags(self, pool: set[int]) -> dict[int, int]:
        cache = os.path.join(self.root, "derived", "video_tags_cache.csv")
        if os.path.exists(cache):
            c = pd.read_csv(cache)
            return dict(zip(c.video_id.astype(int), c.tag_primary.astype(int)))
        path = os.path.join(self.root, "data", "video_features_basic_27k.csv")
        tags, need = {}, set(pool)
        for chunk in pd.read_csv(path, usecols=["video_id", "tag"], chunksize=100_000):
            hit = chunk[chunk.video_id.isin(need)]
            for vid, tag in zip(hit.video_id, hit.tag):
                tags[int(vid)] = primary_tag(tag)
            need -= set(hit.video_id)
            if not need:
                break
        if tags:  # cache the small derived table; never cache raw scans
            os.makedirs(os.path.dirname(cache), exist_ok=True)
            pd.DataFrame({"video_id": list(tags), "tag_primary": list(tags.values())}).to_csv(cache, index=False)
        return tags

    def _bucket(self, video_id: int) -> int:
        return bucket_of(self.tags.get(int(video_id)), int(video_id))

    def _build_indices(self):
        logs = self.logs
        self.replay: dict[tuple[int, int], list[dict]] = {}
        self.user_history: dict[int, list[int]] = {}
        self.user_clicked: dict[int, list[int]] = {}
        for row in logs.itertuples(index=False):
            rec = {"click": float(row.is_click), "like": float(row.is_like),
                   "follow": float(row.is_follow), "comment": float(row.is_comment),
                   "forward": float(row.is_forward), "hate": float(row.is_hate),
                   "long_view": float(row.long_view), "watch": float(row.watch_ratio),
                   "date": int(row.date)}
            self.replay.setdefault((int(row.user_id), int(row.video_id)), []).append(rec)
            self.user_history.setdefault(int(row.user_id), []).append(int(row.video_id))
            if rec["click"]:
                self.user_clicked.setdefault(int(row.user_id), []).append(int(row.video_id))
        # per-video empirical aggregates (smoothing prior m=20 toward global)
        g = logs.groupby("video_id")
        glob_watch, glob_click = float(logs.watch_ratio.mean()), float(logs.is_click.mean())
        agg = pd.DataFrame({"n": g.size(), "watch_sum": g.watch_ratio.sum(),
                            "click_rate": g.is_click.mean(), "long_rate": g.long_view.mean(),
                            "hate_rate": g.is_hate.mean(), "like_rate": g.is_like.mean()})
        agg["quality"] = (agg.watch_sum + 20 * glob_watch) / (agg.n + 20)
        self.video_agg = agg
        self.global_click_rate = glob_click
        self.global_watch_clicked = float(logs.loc[logs.is_click == 1, "watch_ratio"].mean() or 0.3)
        # empirical fallback rates: click given topic-bucket match vs not
        self._watch_pool = logs.loc[logs.is_click == 1, "watch_ratio"].to_numpy()

    # ---------- mappings to MOSAIC types ----------
    def content_item(self, video_id: int) -> ContentItem:
        vid = int(video_id)
        rel = np.full(K, 0.05, dtype=float)
        rel[self._bucket(vid)] = 0.85
        rel /= rel.sum()
        if vid in self.video_agg.index:
            a = self.video_agg.loc[vid]
            quality = clip01(float(a.quality) * 2.0)  # watch ratios centre ~0.14; rescale to [0,1] spread
            habit = clip01(float(a.long_rate) / (float(a.long_rate) + 0.10))
            manip = clip01(float(a.hate_rate) / (float(a.hate_rate) + 0.005))
            novelty = clip01(1.0 - np.log1p(float(a.n)) / np.log1p(float(self.video_agg.n.max())))
        else:  # video never in random log: global priors, maximal novelty
            quality, habit, manip, novelty = 0.3, 0.2, 0.05, 1.0
        return ContentItem(vid, rel, edu=0.5, novelty=novelty, manip=manip,
                           habit=habit, quality=quality)

    def split_user_ids(self, split: str) -> np.ndarray:
        return np.array([u for u in self.user_ids() if user_split(u) == split], dtype=int)

    def replayable_count(self, user_id: int, after: int) -> int:
        """Distinct videos with a logged row for this user on/after `after`
        (the maximum possible replay hits for that user in an episode)."""
        uid = int(user_id)
        return sum(1 for v in self.user_history.get(uid, [])
                   if any(r["date"] >= after for r in self.replay.get((uid, v), [])))

    def clicked_before(self, user_id: int, before_date: int) -> list[int]:
        """Clicked videos strictly before a date (temporal pref estimation:
        preferences may only come from the past relative to replay)."""
        uid = int(user_id)
        return [v for v in self.user_clicked.get(uid, [])
                if any(r["date"] < before_date for r in self.replay.get((uid, v), []) if r["click"])]

    def user_params(self, user_id: int, before_date: int | None = None) -> UserParams:
        uid = int(user_id)
        hist = list(self.user_history.get(uid, []))
        clicked = self.clicked_before(uid, before_date) if before_date else list(self.user_clicked.get(uid, []))
        counts = np.full(K, 1.0)  # smoothing toward uniform-global
        for v in clicked:
            counts[self._bucket(v)] += 1.0
        pref0 = counts / counts.sum()
        n = max(len(hist), 1)
        repeats = 1.0 - len(set(hist)) / n
        hate_rate = float(np.mean([r["hate"] for v in hist
                                   for r in self.replay.get((uid, v), [])])) if hist else 0.0
        degree = str(self.users.loc[uid, "user_active_degree"]) if uid in self.users.index else "middle_active"
        fatigue = {"low_active": 1.6, "single_low_active": 1.7, "middle_active": 1.1,
                   "high_active": 0.8, "full_active": 0.6}.get(degree, 1.0)
        return UserParams(
            pref0=pref0, novelty_pref=clip01(len(set(self._bucket(v) for v in hist)) / K),
            diversity_pref=clip01(len(set(self._bucket(v) for v in hist)) / K),
            quality_sens=1.0, fatigue_sens=fatigue, recovery=float(np.clip(2.0 - fatigue, 0.2, 2.0)),
            trust_gain=1.0, trust_loss=1.4,
            manip_suscept=clip01(hate_rate * 20 + 0.3), habit_sens=clip01(repeats * 1.5),
            term_base=float(np.clip(2.0 / (n + 50), 0, 0.05)), user_id=uid)

    def user_ids(self) -> np.ndarray:
        return np.array(sorted(self.user_history), dtype=int)

    def match_click_rate(self, match: bool) -> float:
        """Empirical P(click) in the random log given bucket match to the
        user's most-clicked bucket (used only on replay misses)."""
        if not hasattr(self, "_match_rates"):
            tops = {u: int(np.argmax(self.user_params(u).pref0)) for u in self.user_history}
            sel = {True: [], False: []}
            for (u, v), rows in self.replay.items():
                sel[self._bucket(v) == tops[u]].extend(r["click"] for r in rows)
            self._match_rates = {k: (float(np.mean(v)) if v else self.global_click_rate)
                                 for k, v in sel.items()}
        return self._match_rates[bool(match)]
