"""Selection benchmark (remaining-work items 1 + 14): does a learned PPO
policy, when the VALIDATION-SELECTED checkpoint is served instead of the
final one, beat the heuristic at benchmark scale — and at what trust cost?

Design: scenarios B1-B5 x training seeds 0-2, 10240 steps, snapshots every
2560 steps evaluated on the validation namespace (seeds 2000+). Two serving
variants come from the SAME training run's snapshots:
  selected            : standard rule (max engagement among feasible)
  selected_trustfloor : trust >= heuristic validation trust (guarded rule)
Test: id_test, 20 episodes, identical seeds for every policy (paired by
episode). Family statistics: paired t-tests on per-episode engagement
diffs vs heuristic, Holm-corrected across all scenario x variant tests
(environment.benchmark.holm_correction).

Usage: python scripts/run_selection_benchmark.py [steps] [seeds]
Artefact: experiments/selection_benchmark/summary.json
"""
import copy, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from scipy import stats
from environment.environment import MosaicEnv
from environment.benchmark import SCENARIOS, evaluate, holm_correction
from environment.algorithms import PPOTrainer, BASELINES
from environment.checkpointing import eval_on_validation, select_checkpoint

VARIANTS = ("selected", "selected_trustfloor")


def train_capture(scenario, seed, steps, interval):
    cfg = SCENARIOS[scenario]
    tr = PPOTrainer(lambda: MosaicEnv(cfg), mode="ppo", seed=seed)
    snaps, records, done = {}, [], 0
    while done < steps:
        tr.train(total_steps=min(interval, steps - done), rollout=512)
        done += interval
        rec = {"step": done, **eval_on_validation(tr, scenario, 20)}
        records.append(rec)
        snaps[done] = copy.deepcopy(tr.net.state_dict())
        print(f"  {scenario} s{seed} ckpt={done} eng={rec['genuine_engagement']:.3f} "
              f"collapsed={rec['collapsed']}", flush=True)
    return tr, snaps, records


def main(steps=10240, seeds=(0, 1, 2)):
    interval = max(steps // 4, 512)
    family = []  # (label, p_raw, diff_mean) across scenario x variant
    out = {"steps": steps, "seeds": list(seeds), "scenarios": {}}
    for sc in SCENARIOS:
        heur_val = evaluate(BASELINES["heuristic"], sc, split="val", n_episodes=20)
        heur_test = evaluate(BASELINES["heuristic"], sc, split="id_test", n_episodes=20)
        heur_eng_eps = np.asarray(heur_test["_R"])[:, 0]
        scen = {"heuristic": {"val_engagement": heur_val["genuine_engagement_mean"],
                              "val_trust": heur_val["trust_final_mean"],
                              "test_engagement": heur_test["genuine_engagement_mean"],
                              "test_trust": heur_test["trust_final_mean"]},
                "variants": {v: {"per_seed": []} for v in VARIANTS}}
        for seed in seeds:
            t0 = time.time()
            tr, snaps, records = train_capture(sc, seed, steps, interval)
            sels = {"selected": select_checkpoint([dict(r) for r in records]),
                    "selected_trustfloor": select_checkpoint(
                        [dict(r) for r in records], trust_floor=heur_val["trust_final_mean"])}
            for v in VARIANTS:
                tr.net.load_state_dict(snaps[sels[v]["selected_step"]])
                res = evaluate(lambda o, e, r, t=tr: t.predict(o, e.action_masks()),
                               sc, split="id_test", n_episodes=20)
                scen["variants"][v]["per_seed"].append({
                    "seed": seed, "selected_step": sels[v]["selected_step"],
                    "feasible": sels[v]["feasible"],
                    "trust_floor_met": sels[v].get("trust_floor_met"),
                    "final_engagement": records[-1]["genuine_engagement"],
                    "final_collapsed": records[-1]["collapsed"],
                    "test_engagement": res["genuine_engagement_mean"],
                    "test_trust": res["trust_final_mean"],
                    "_eng_eps": np.asarray(res["_R"])[:, 0].tolist()})
            print(f"{sc} seed={seed} done in {time.time()-t0:.0f}s", flush=True)
        for v in VARIANTS:
            rows = scen["variants"][v]["per_seed"]
            diffs = np.concatenate([np.asarray(r["_eng_eps"]) - heur_eng_eps for r in rows])
            p = float(stats.ttest_1samp(diffs, 0.0).pvalue) if len(diffs) > 2 else 1.0
            family.append((f"{sc}:{v}", p, float(diffs.mean())))
            scen["variants"][v].update({
                "test_engagement_mean": float(np.mean([r["test_engagement"] for r in rows])),
                "test_trust_mean": float(np.mean([r["test_trust"] for r in rows])),
                "eng_diff_vs_heuristic": float(diffs.mean()),
                "final_collapsed_seeds": int(sum(r["final_collapsed"] for r in rows))})
            for r in rows:  # strip per-episode arrays from the artefact
                r.pop("_eng_eps")
        out["scenarios"][sc] = scen
    adj = holm_correction([p for _, p, _ in family])
    out["family_holm"] = {label: {"p_raw": p, "p_holm": a, "eng_diff": d}
                          for (label, p, d), a in zip(family, adj)}
    wins = [k for k, v in out["family_holm"].items() if v["eng_diff"] > 0 and v["p_holm"] < 0.05]
    out["verdict"] = {"holm_significant_engagement_wins": wins,
                      "note": "paired per-episode engagement diffs vs heuristic, Holm across scenario x variant"}
    os.makedirs("experiments/selection_benchmark", exist_ok=True)
    json.dump(out, open("experiments/selection_benchmark/summary.json", "w"), indent=2, default=float)
    for sc, s in out["scenarios"].items():
        h = s["heuristic"]
        vs = " | ".join(f"{v} eng={s['variants'][v]['test_engagement_mean']:.3f} "
                        f"trust={s['variants'][v]['test_trust_mean']:.3f} "
                        f"diff={s['variants'][v]['eng_diff_vs_heuristic']:+.3f}"
                        for v in VARIANTS)
        print(f"{sc}: heuristic eng={h['test_engagement']:.3f} trust={h['test_trust']:.3f} | {vs}")
    print("holm-significant engagement wins:", wins)
    print("wrote experiments/selection_benchmark/summary.json")
    return out


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 10240,
         tuple(int(s) for s in sys.argv[2].split(",")) if len(sys.argv) > 2 else (0, 1, 2))
