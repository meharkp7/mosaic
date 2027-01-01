"""Statistical hardening over frozen artefacts (no new training):
paired per-seed comparisons (same training seeds, same evaluation protocol)
with bootstrap 95% CIs on the mean paired difference, Wilcoxon signed-rank
tests, and Holm correction within each comparison family. n=5 seeds is
indicative: Wilcoxon at n=5 cannot reach p<0.05 two-sided (min p=0.0625);
CIs are the primary evidence and are reported as such.
Artefact: experiments/policy_benchmark/stats.json"""
from __future__ import annotations
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from scipy import stats

ROOT = "experiments/policy_benchmark"
RNG = np.random.default_rng(20261229)


def boot_ci(diffs, n_boot=10000):
    diffs = np.asarray(diffs, dtype=float)
    idx = RNG.integers(0, len(diffs), size=(n_boot, len(diffs)))
    means = diffs[idx].mean(axis=1)
    return [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))]


def paired(a_by_key, b_by_key, metric):
    keys = sorted(set(a_by_key) & set(b_by_key))
    diffs = [a_by_key[k][metric] - b_by_key[k][metric] for k in keys]
    if len(diffs) >= 3 and np.any(np.array(diffs) != 0):
        w = stats.wilcoxon(diffs, alternative="two-sided")
        p = float(w.pvalue)
    else:
        p = 1.0
    return {"n": len(keys), "metric": metric, "mean_diff": float(np.mean(diffs)),
            "diffs": [round(float(d), 4) for d in diffs], "ci95": boot_ci(diffs), "wilcoxon_p_raw": p}


def holm(pvals):
    order = np.argsort(pvals); m = len(pvals); adj = np.empty(m); running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * pvals[i]); adj[i] = min(1.0, running)
    return adj.tolist()


def family(name, comparisons):
    ps = [c["wilcoxon_p_raw"] for c in comparisons]
    for c, pa in zip(comparisons, holm(ps)):
        c["wilcoxon_p_holm"] = float(pa)
    return {"family": name, "note": "n=5 paired seeds; Wilcoxon min achievable two-sided p=0.0625 at n=5, so CIs are primary evidence.",
            "comparisons": comparisons}


def keyed(rows, filt):
    return {(r["scenario"], r["seed"]): r for r in rows if filt(r)}


def main():
    c5 = json.load(open(f"{ROOT}/confirm5.json"))["rows"]
    lc = json.load(open(f"{ROOT}/lr_confirm.json"))["rows"]
    l2c = json.load(open(f"{ROOT}/lr2_constrained.json"))["rows"]
    gw = json.load(open(f"{ROOT}/groupwise_confirm.json"))["rows"]
    tf = json.load(open(f"{ROOT}/trust_floor.json"))["rows"]
    heur = json.load(open(f"{ROOT}/confirm5.json")).get("heuristic", {})
    out = {"heuristic_reference": heur, "families": []}

    scenarios = ["B1_stationary", "B2_heterogeneous", "B3_drift", "B4_partial", "B5_shift"]
    lr2 = keyed(lc, lambda r: r["kind"] == "lr2_ppo")
    lr1 = keyed(c5, lambda r: r["mode"] == "ppo" and r.get("arch") == "scorer")
    comps = []
    for sc in scenarios:
        a = {k: v for k, v in lr2.items() if k[0] == sc}; b = {k: v for k, v in lr1.items() if k[0] == sc}
        if a and b: comps.append(paired(a, b, "best_eng") | {"scenario": sc})
    out["families"].append(family("lr2e-3_vs_lr1e-3_ppo_best_eng", comps))

    gwk = keyed(gw, lambda r: True)
    comps = []
    for sc in scenarios:
        a = {k: v for k, v in gwk.items() if k[0] == sc}; b = {k: v for k, v in lr2.items() if k[0] == sc}
        comps.append(paired(a, b, "best_eng") | {"scenario": sc})
    out["families"].append(family("groupwise_vs_standard_at_lr2e-3_best_eng", comps))

    tfk = keyed(tf, lambda r: True)
    comps = []
    for sc in ("B1_stationary", "B2_heterogeneous", "B5_shift"):
        a = {k: v for k, v in tfk.items() if k[0] == sc}; b = {k: v for k, v in lr2.items() if k[0] == sc}
        comps.append(paired(a, b, "best_trust") | {"scenario": sc, "contrast": "trust"})
        comps.append(paired(a, b, "best_eng") | {"scenario": sc, "contrast": "engagement_cost"})
    out["families"].append(family("trustfloor_vs_standard_selection", comps))

    comps = []
    for sc in ("B2_heterogeneous", "B5_shift"):
        b = {k: v for k, v in lr2.items() if k[0] == sc}
        for mode in ("lagrangian", "cvar", "adaptive"):
            a = {(r["scenario"], r["seed"]): r for r in l2c if r["kind"] == "constrained" and r["scenario"] == sc and r["mode"] == mode}
            comps.append(paired(a, b, "best_eng") | {"scenario": sc, "mode": mode, "contrast": "engagement"})
            comps.append(paired(a, b, "best_trust") | {"scenario": sc, "mode": mode, "contrast": "trust"})
    out["families"].append(family("constrained_lr2_vs_ppo_lr2", comps))

    json.dump(out, open(f"{ROOT}/stats.json", "w"), indent=2)
    for fam in out["families"]:
        print(f"== {fam['family']}")
        for c in fam["comparisons"]:
            lab = c.get("scenario", "") + (" " + c["mode"] if "mode" in c else "") + (" " + c["contrast"] if "contrast" in c else "")
            print(f"  {lab}: mean_diff={c['mean_diff']:+.3f} CI[{c['ci95'][0]:+.3f},{c['ci95'][1]:+.3f}] p={c['wilcoxon_p_raw']:.3f} p_holm={c['wilcoxon_p_holm']:.3f} n={c['n']}")
    print("saved", f"{ROOT}/stats.json")


if __name__ == "__main__":
    main()
