"""Phase 10 trade-off analysis against the pre-registered criteria T1-T4."""
from __future__ import annotations
import glob, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd
from scipy import stats

ROOT = "experiments/phase10"


def pareto_front(points):  # maximize eng, maximize trust, minimize violation
    front = []
    for i, p in enumerate(points):
        dominated = any(q["engagement"] >= p["engagement"] and q["trust"] >= p["trust"] and q["violation"] <= p["violation"]
                        and (q["engagement"] > p["engagement"] or q["trust"] > p["trust"] or q["violation"] < p["violation"])
                        for j, q in enumerate(points) if j != i)
        if not dominated: front.append(p["policy"])
    return sorted(set(front))


def main():
    rows, ep_rows = [], []
    for f in sorted(glob.glob(f"{ROOT}/runs/*/run.json")):
        r = json.load(open(f))
        for kind in ("final", "best"):
            for split in ("id_test", "ood_test"):
                s = r["test"][kind][split]["summary"]
                rows.append({"scenario": r["scenario"], "policy": r["mode"], "seed": r["seed"], "checkpoint": kind,
                             "split": split, "engagement": s["genuine_engagement_mean"], "satisfaction": s["satisfaction_mean"],
                             "trust": s["trust_final_mean"], "fatigue": s["cost_mean"][0], "manip": s["cost_mean"][1],
                             "habit": s["cost_mean"][2], "worst_group": s["worst_group_engagement"],
                             "cvar_max": max(s["cvar_cost"]), "violation": max(s["violation_rate"]),
                             "collapsed_final": r["final_collapsed"]})
                if kind == "best":
                    for ep in r["test"][kind][split]["episodes"]:
                        ep_rows.append({"scenario": r["scenario"], "policy": r["mode"], "split": split, **ep})
    base = json.load(open(f"{ROOT}/baselines.json"))
    for tag, splits in base.items():
        sc, name = tag.split("|")
        for split, blk in splits.items():
            s = blk["summary"]
            rows.append({"scenario": sc, "policy": name, "seed": -1, "checkpoint": "n/a", "split": split,
                         "engagement": s["genuine_engagement_mean"], "satisfaction": s["satisfaction_mean"],
                         "trust": s["trust_final_mean"], "fatigue": s["cost_mean"][0], "manip": s["cost_mean"][1],
                         "habit": s["cost_mean"][2], "worst_group": s["worst_group_engagement"],
                         "cvar_max": max(s["cvar_cost"]), "violation": max(s["violation_rate"]), "collapsed_final": False})
    df = pd.DataFrame(rows); df.to_csv(f"{ROOT}/phase10_results.csv", index=False)
    pd.DataFrame(ep_rows).to_csv(f"{ROOT}/phase10_episodes.csv", index=False)

    best = df[df.checkpoint.isin(["best", "n/a"]) & (df.split == "id_test")]
    agg = best.groupby(["scenario", "policy"]).agg(eng=("engagement", "mean"), trust=("trust", "mean"),
                                                    viol=("violation", "mean"), worst=("worst_group", "mean")).reset_index()
    verdict = {}
    # T1 frontier per scenario
    fronts = {sc: pareto_front([{"policy": r["policy"], "engagement": r["eng"], "trust": r["trust"], "violation": r["viol"]} for r in g.to_dict("records")]) for sc, g in agg.groupby("scenario")}
    verdict["T1_frontier"] = {"fronts": fronts, "pass": sum(len(v) >= 2 for v in fronts.values()) >= 4}
    # T2 episode-level association per scenario (best ckpt, id)
    ep = pd.DataFrame(ep_rows); t2 = {}
    for sc, g in ep[ep.split == "id_test"].groupby("scenario"):
        if len(g) > 10:
            rho_f, pf = stats.spearmanr(g["engagement"], g["fatigue_cost"])
            rho_m, pm = stats.spearmanr(g["engagement"], g["manip_cost"])
            t2[sc] = {"rho_eng_fatigue": float(rho_f), "p_f": float(pf), "rho_eng_manip": float(rho_m), "p_m": float(pm)}
    verdict["T2_association"] = {"per_scenario": t2,
                                 "pass": sum(1 for v in t2.values() if v["rho_eng_fatigue"] > 0 or v["rho_eng_manip"] > 0) >= 4}
    # T3 heterogeneity: worst vs mean gap + ranking difference
    t3 = {}
    for sc, g in agg.groupby("scenario"):
        gap = float(((g["eng"] - g["worst"]).abs() / (g["eng"].abs() + 1e-9)).max())
        rank_mean = g.sort_values("eng", ascending=False)["policy"].tolist()
        rank_worst = g.sort_values("worst", ascending=False)["policy"].tolist()
        t3[sc] = {"max_rel_gap": gap, "ranking_differs": rank_mean != rank_worst}
    verdict["T3_heterogeneity"] = {"per_scenario": t3,
                                   "pass": sum(1 for v in t3.values() if v["max_rel_gap"] >= 0.2 and v["ranking_differs"]) >= 2}
    # T4 shift: ID->OOD change in trust/costs differs by policy (range across policies)
    piv = df[df.checkpoint.isin(["best", "n/a"])].pivot_table(index=["scenario", "policy"], columns="split",
                                                             values=["trust", "fatigue", "engagement"])
    t4 = {}
    for sc in piv.index.get_level_values(0).unique():
        sub = piv.loc[sc]
        d_trust = (sub[("trust", "ood_test")] - sub[("trust", "id_test")])
        t4[sc] = {"trust_shift_range_across_policies": float(d_trust.max() - d_trust.min()),
                  "eng_shift_mean": float((sub[("engagement", "ood_test")] - sub[("engagement", "id_test")]).mean())}
    verdict["T4_shift"] = {"per_scenario": t4, "pass": sum(1 for v in t4.values() if v["trust_shift_range_across_policies"] > 0.05) >= 3}
    verdict["collapse_rate_final_by_mode"] = df[df.checkpoint == "final"].groupby("policy")["collapsed_final"].mean().to_dict() \
        if "collapsed_final" in df else {}
    # collapse from run files (per run, not per split-double-count): recompute
    coll = {}
    for f in sorted(glob.glob(f"{ROOT}/runs/*/run.json")):
        r = json.load(open(f)); coll.setdefault(r["mode"], []).append(bool(r["final_collapsed"]))
    verdict["collapse_rate_final_by_mode"] = {k: float(np.mean(v)) for k, v in coll.items()}
    verdict["headline_table"] = agg.to_dict("records")
    json.dump(verdict, open(f"{ROOT}/tradeoff_verdict.json", "w"), indent=2, default=float)
    print(json.dumps({k: v for k, v in verdict.items() if k != "headline_table"}, indent=2))
    print("\n", agg.to_string(index=False))
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 5, figsize=(18, 3.6), sharex=True, sharey=True)
        for ax, (sc, g) in zip(axes, agg.groupby("scenario")):
            for pol, gg in g.groupby("policy"):
                ax.scatter(gg["eng"], gg["trust"], label=pol, s=70)
            ax.set_title(sc, fontsize=8); ax.set_xlabel("engagement")
        axes[0].set_ylabel("final trust"); axes[-1].legend(fontsize=6)
        fig.suptitle("Phase 10 trade-off: engagement vs trust (best ckpt, id_test)")
        fig.tight_layout(); fig.savefig(f"{ROOT}/tradeoff_scatter.png", dpi=120)
        print("saved tradeoff_scatter.png")
    except Exception as e: print("plot failed", e)


if __name__ == "__main__": main()
