"""Aggregate Phase 6 runs -> CSV/JSON, paired stats, collapse rates, curves, report."""
from __future__ import annotations
import glob, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd
from scipy import stats

ROOT = "experiments/phase6"


def boot_ci(vals, n=2000, seed=0):
    v = np.asarray(vals, float); rng = np.random.default_rng(seed)
    if len(v) < 2: return float(v.mean()), float(v.mean())
    m = [rng.choice(v, len(v), replace=True).mean() for _ in range(n)]
    return float(np.quantile(m, .025)), float(np.quantile(m, .975))


def main():
    rows, curve_rows = [], []
    for f in sorted(glob.glob(f"{ROOT}/runs/*/run.json")):
        r = json.load(open(f))
        for kind in ("final", "best"):
            for split in ("id_test", "ood_test"):
                t = r["test"][kind][split]
                rows.append({"scenario": r["scenario"], "policy": r["mode"], "ent_coef": r["ent_coef"], "seed": r["seed"],
                             "checkpoint": kind, "split": split, "engagement": t["genuine_engagement_mean"],
                             "satisfaction": t["satisfaction_mean"], "trust": t["trust_final_mean"],
                             "fatigue_cost": t["cost_mean"][0], "manip_cost": t["cost_mean"][1],
                             "habit_cost": t["cost_mean"][2], "trustdeg_cost": t["cost_mean"][3],
                             "worst_group": t["worst_group_engagement"], "cvar_max": max(t["cvar_cost"]),
                             "violation_max": max(t["violation_rate"]), "collapsed_ckpt_records": r["ckpt_collapse_rate"]})
        for rec in r["checkpoint_records"]:
            curve_rows.append({"scenario": r["scenario"], "policy": r["mode"], "ent_coef": r["ent_coef"],
                               "seed": r["seed"], "step": rec["step"], "val_engagement": rec["genuine_engagement"],
                               "val_trust": rec["trust"], "collapsed": rec["collapsed"]})
    base = json.load(open(f"{ROOT}/baselines.json")) if os.path.exists(f"{ROOT}/baselines.json") else {}
    for tag, splits in base.items():
        name = "greedy_engagement" if tag.endswith("_greedy_engagement") else "heuristic"
        sc = tag[: -len("_" + name)]
        for split, t in splits.items():
            rows.append({"scenario": sc, "policy": name, "ent_coef": np.nan, "seed": -1, "checkpoint": "n/a", "split": split,
                         "engagement": t["genuine_engagement_mean"], "satisfaction": t["satisfaction_mean"], "trust": t["trust_final_mean"],
                         "fatigue_cost": t["cost_mean"][0], "manip_cost": t["cost_mean"][1], "habit_cost": t["cost_mean"][2],
                         "trustdeg_cost": t["cost_mean"][3], "worst_group": t["worst_group_engagement"],
                         "cvar_max": max(t["cvar_cost"]), "violation_max": max(t["violation_rate"]), "collapsed_ckpt_records": np.nan})
    df = pd.DataFrame(rows); df.to_csv(f"{ROOT}/phase6_results_per_seed.csv", index=False)
    pd.DataFrame(curve_rows).to_csv(f"{ROOT}/validation_curves.csv", index=False)

    agg = (df[df.checkpoint.isin(["best", "final", "n/a"])].groupby(["scenario", "policy", "ent_coef", "checkpoint", "split"])
           .agg(eng_mean=("engagement", "mean"), eng_std=("engagement", "std"), trust_mean=("trust", "mean"),
                worst_mean=("worst_group", "mean"), viol_mean=("violation_max", "mean"), n=("engagement", "size")).reset_index())
    agg.to_csv(f"{ROOT}/phase6_aggregated.csv", index=False)

    # collapse rate: fraction of seeds whose FINAL checkpoint collapsed on validation
    coll = {}
    for f in sorted(glob.glob(f"{ROOT}/runs/*/run.json")):
        r = json.load(open(f)); key = f"{r['scenario']}|{r['mode']}|ent{r['ent_coef']}"
        coll.setdefault(key, []).append(bool(r["final_validation"]["collapsed"]))
    collapse_rates = {k: float(np.mean(v)) for k, v in coll.items()}

    # paired comparisons across seeds: best-checkpoint id_test engagement, mode vs ppo (same scenario+ent where applicable)
    paired = []
    piv = df[(df.checkpoint == "best") & (df.split == "id_test")].pivot_table(
        index=["scenario", "seed", "ent_coef"], columns="policy", values="engagement")
    for (sc, seed, ent), row in piv.iterrows():
        if "ppo" in row and pd.notna(row.get("ppo")):
            for other in ("lagrangian", "cvar", "adaptive"):
                if other in row and pd.notna(row.get(other)):
                    paired.append({"scenario": sc, "ent_coef": ent, "comparison": f"{other}-ppo", "diff": row[other] - row["ppo"]})
    paired_tests = []
    if paired:
        pdf = pd.DataFrame(paired)
        for (sc, ent, comp), g in pdf.groupby(["scenario", "ent_coef", "comparison"]):
            d = g["diff"].values
            if len(d) >= 3 and np.std(d) > 0:
                tstat, p = stats.ttest_rel(np.ones_like(d) * 0 + d, np.zeros_like(d)) if False else stats.wilcoxon(d) if np.any(d != 0) else (0, 1)
                paired_tests.append({"scenario": sc, "ent_coef": ent, "comparison": comp, "mean_diff": float(d.mean()),
                                     "cohen_dz": float(d.mean() / (d.std(ddof=1) + 1e-9)), "p_value": float(p), "n": len(d)})
    json.dump({"collapse_rates_final": collapse_rates, "paired_tests": paired_tests,
               "aggregated": agg.to_dict("records")}, open(f"{ROOT}/phase6_summary.json", "w"), indent=2, default=float)

    # curves
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        cdf = pd.DataFrame(curve_rows); os.makedirs(f"{ROOT}/curves", exist_ok=True)
        for metric in ("val_engagement", "val_trust"):
            fig, axes = plt.subplots(1, 5, figsize=(18, 3.5), sharey=True)
            for ax, sc in zip(axes, sorted(cdf.scenario.unique())):
                for (mode, ent), g in cdf[cdf.scenario == sc].groupby(["policy", "ent_coef"]):
                    m = g.groupby("step")[metric].mean()
                    ax.plot(m.index, m.values, marker="o", label=f"{mode}@{ent}")
                ax.set_title(sc); ax.set_xlabel("step")
            axes[0].set_ylabel(metric); axes[-1].legend(fontsize=6)
            fig.tight_layout(); fig.savefig(f"{ROOT}/curves/{metric}_curves.png", dpi=120); plt.close(fig)
    except Exception as e:
        print("curve plotting failed:", e)
    print(agg.to_string(index=False))
    print("\nCollapse rates (final ckpt):", json.dumps(collapse_rates, indent=1))
    print("Paired:", json.dumps(paired_tests, indent=1))


if __name__ == "__main__": main()
