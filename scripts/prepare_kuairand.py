"""Reproducible KuaiRand preparation (v0.9): verifies raw files, builds the
derived tag cache, and writes derived/manifest.json (checksums + counts).
A clean checkout runs:  python scripts/prepare_kuairand.py
Verification only:     python scripts/prepare_kuairand.py --check
Nothing outside KuaiRand-27K/derived/ is written."""
import hashlib, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from environment.kuairand import KuaiRandData, DEFAULT_ROOT

REQUIRED = ["data/log_random_4_22_to_5_08_27k.csv", "data/user_features_27k.csv",
            "data/video_features_basic_27k.csv"]

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""): h.update(chunk)
    return h.hexdigest()

def build(root):
    missing = [r for r in REQUIRED if not os.path.exists(os.path.join(root, r))]
    if missing: raise SystemExit(f"missing raw KuaiRand files under {root}: {missing}")
    data = KuaiRandData(root)
    manifest = {"root": os.path.basename(root.rstrip("/")),
                "random_log_sha256": sha256(os.path.join(root, REQUIRED[0])),
                "rows": int(len(data.logs)), "users": int(data.logs.user_id.nunique()),
                "videos": int(data.logs.video_id.nunique()), "tags_cached": len(data.tags),
                "click_rate_random": float(data.global_click_rate),
                "date_min": int(data.logs.date.min()), "date_max": int(data.logs.date.max()),
                "splits": {s: int(len(data.split_user_ids(s))) for s in ("train", "val", "test")},
                "test_users_eligible_min12_after_20220501": int(sum(
                    data.replayable_count(int(u), 20220501) >= 12 for u in data.split_user_ids("test")))}
    os.makedirs(os.path.join(root, "derived"), exist_ok=True)
    json.dump(manifest, open(os.path.join(root, "derived", "manifest.json"), "w"), indent=2)
    print(json.dumps(manifest, indent=2))
    print(f"wrote {root}/derived/manifest.json + video_tags_cache.csv")
    return manifest

def check(root):
    path = os.path.join(root, "derived", "manifest.json")
    if not os.path.exists(path): raise SystemExit("no manifest: run prepare first")
    old = json.load(open(path))
    cur_sha = sha256(os.path.join(root, REQUIRED[0]))
    ok = cur_sha == old["random_log_sha256"]
    print(f"manifest rows={old['rows']} users={old['users']} videos={old['videos']} sha_match={ok}")
    if not ok: raise SystemExit("random log checksum mismatch -- dataset changed; re-run prepare")
    print("check OK")

if __name__ == "__main__":
    root = os.environ.get("KUAIRAND_ROOT", DEFAULT_ROOT)
    check(root) if "--check" in sys.argv else build(root)
