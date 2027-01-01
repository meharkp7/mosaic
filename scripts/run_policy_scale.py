"""Policy scale + mode + comparator study (items 1, 2-CVaR, 4, 14).

Scales the earlier B1-B5 probe to 20480 steps and all four PPO modes on
the two diagnostic scenarios (B2 in-distribution, B5 shift), seeds 0-2,
serving the validation-selected checkpoint. Comparators (item 4) are
evaluated on identical id_test episodes: heuristic, wellbeing_greedy and
diverse_greedy (Pareto-style scorers), PacingPolicy and the
UnifiedController (feedback controllers). Every learned/baseline row is
tested against the heuristic on paired per-episode engagement diffs,
Holm-corrected across the whole family (item 14).

Usage: python scripts/run_policy_scale.py [steps] [seeds]
Artefact: experiments/policy_scale/summary.json
"""
import copy, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from scipy import stats
from environment.environment import MosaicEnv
from environment.benchmark import SCENARIOS, evaluate, summarize, holm_correction
from environment.algorithms import PPOTrainer, BASELINES
from environment.checkpointing import eval_on_validation, select_checkpoint
from environment.pacing import PacingPolicy
from environment.unified_controller import UnifiedController, DIMS

SCENARIOS_SUB = ("B2_heterogeneous", "B5_shift")
MODES = ("ppo", "lagrangian", "cvar", "adaptive")
INF = {d: 1e18 for d in DIMS}


def train_selected(mode, scenario, seed, steps, interval):
    cfg = SCENARIOS[scenario]
    tr = PPOTrainer(lambda: MosaicEnv(cfg), mode=mode, seed=seed)
    snaps, records, done = {}, [], 0
    while done < steps:
        tr.train(total_steps=min(interval, steps - done), rollout=512)
        done += interval
        rec = {"step": done, **eval_on_validation(tr, scenario, 20)}
        records.append(rec); snaps[done] = copy.deepcopy(tr.net.state_dict())
    sel = select_checkpoint([dict(r) for r in records])
    tr.net.load_state_dict(snaps[sel["selected_step"]])
    return tr, sel, records[-1]


def eval_eps(policy_fn, scenario, n=20, seed_base=3000, shifted=False):
    cfg = SCENARIOS[scenario]; pol = policy_fn; rows, eps = [], []
    for i in range(n):
        env = MosaicEnv(cfg); obs, info = env.reset(seed=seed_base + i, options={"shifted": shifted})
        rng = np.random.default_rng(seed_base + i)
        tot_r, tot_c, done = np.zeros(5), np.zeros(4), False
        while not done:
            obs, r, t, tr, info = env.step(pol(obs, env, rng))
            tot_r += info["reward_vector"]; tot_c += info["cost_vector"]; done = t or tr
        eps.append(float(tot_r[0])); rows.append({"reward": tot_r, "cost": tot_c,
                     "trust_final": env.state.trust, "trust_min": env.state.trust,
                     "vuln": env.params.vulnerability})
    s = summarize(rows)
    return {"eng": s["genuine_engagement_mean"], "trust": s["trust_final_mean"], "eps": eps}


def main(steps=20480, seeds=(0, 1, 2)):
    interval = max(steps // 4, 512)
    family, out = [], {"steps": steps, "seeds": list(seeds), "scenarios": {}}
    comparators = {
        "heuristic": lambda: BASELINES["heuristic"],
        "wellbeing_greedy": lambda: BASELINES["wellbeing_greedy"],
        "diverse_greedy": lambda: BASELINES["diverse_greedy"],
        "pacing": lambda: PacingPolicy(base="heuristic", pause_every=6),
        "unified_tracking": lambda: UnifiedController(budgets=dict(INF), belief_kind="tracking", seed=0),
    }
    for sc in SCENARIOS_SUB:
        rows = {}
        learned = {}
        heur = eval_eps(comparators["heuristic"](), sc)
        rows["heuristic"] = heur
        for name, make in comparators.items():
            if name == "heuristic": continue
            r = eval_eps(make(), sc)
            rows[name] = r
            d = np.asarray(r["eps"]) - np.asarray(heur["eps"])
            family.append((f"{sc}:{name}", float(stats.ttest_1samp(d, 0).pvalue), float(d.mean())))
            print(f"{sc} comparator {name}: eng={r['eng']:.3f} trust={r['trust']:.3f} diff={d.mean():+.3f}", flush=True)
        for mode in MODES:
            per_seed = []
            for seed in seeds:
                t0 = time.time()
                tr, sel, final = train_selected(mode, sc, seed, steps, interval)
                fn = lambda o, e, rng, t=tr: t.predict(o, e.action_masks())
                r = eval_eps(fn, sc)
                row = {"seed": seed, "selected_step": sel["selected_step"],
                       "final_collapsed": final["collapsed"], "eng": r["eng"],
                       "trust": r["trust"], "eps": r["eps"]}
                if sc == "B5_shift":
                    ro = eval_eps(fn, sc, seed_base=4000, shifted=True)
                    row.update({"ood_eng": ro["eng"], "ood_trust": ro["trust"], "ood_eps": ro["eps"]})
                per_seed.append(row)
                print(f"{sc} {mode} s{seed}: sel@{sel['selected_step']} eng={r['eng']:.3f} "
                      f"trust={r['trust']:.3f} final_collapsed={final['collapsed']} ({time.time()-t0:.0f}s)", flush=True)
            learned[mode] = per_seed
            diffs = np.concatenate([np.asarray(p["eps"]) - np.asarray(heur["eps"]) for p in per_seed])
            family.append((f"{sc}:{mode}_selected", float(stats.ttest_1samp(diffs, 0).pvalue), float(diffs.mean())))
            rows[f"{mode}_selected"] = {
                "eng": float(np.mean([p["eng"] for p in per_seed])),
                "trust": float(np.mean([p["trust"] for p in per_seed])),
                "eng_diff": float(diffs.mean()),
                "final_collapsed_seeds": int(sum(p["final_collapsed"] for p in per_seed))}

        def pub(r): return {"engagement": r["eng"], "trust": r["trust"],
                            **({"eng_diff_vs_heuristic": r["eng_diff"]} if "eng_diff" in r else {}),
                            **({"final_collapsed_seeds": r["final_collapsed_seeds"]} if "final_collapsed_seeds" in r else {})}
        out["scenarios"][sc] = {k: pub(v) for k, v in rows.items()}
        if sc == "B5_shift":
            # the scenario's actual test: OOD population shift (seeds 4000+)
            ood = {}
            heur_ood = eval_eps(comparators["heuristic"](), sc, seed_base=4000, shifted=True)
            ood["heuristic"] = heur_ood
            for name, make in comparators.items():
                if name == "heuristic": continue
                r = eval_eps(make(), sc, seed_base=4000, shifted=True)
                ood[name] = r
                d = np.asarray(r["eps"]) - np.asarray(heur_ood["eps"])
                family.append((f"{sc}_ood:{name}", float(stats.ttest_1samp(d, 0).pvalue), float(d.mean())))
            for mode in MODES:
                ps = learned[mode]
                diffs_ood = np.concatenate([np.asarray(p["ood_eps"]) - np.asarray(heur_ood["eps"]) for p in ps])
                family.append((f"{sc}_ood:{mode}_selected",
                               float(stats.ttest_1samp(diffs_ood, 0).pvalue), float(diffs_ood.mean())))
                ood[f"{mode}_selected"] = {
                    "eng": float(np.mean([p["ood_eng"] for p in ps])),
                    "trust": float(np.mean([p["ood_trust"] for p in ps])),
                    "eng_diff": float(diffs_ood.mean())}
            out["scenarios"]["B5_shift_ood"] = {k: pub(v) for k, v in ood.items()}
            print(f"B5 ood: heuristic eng={heur_ood['eng']:.3f} trust={heur_ood['trust']:.3f}", flush=True)
    adj = holm_correction([p for _, p, _ in family])
    out["family_holm"] = {k: {"p_raw": p, "p_holm": a, "eng_diff": d} for (k, p, d), a in zip(family, adj)}
    out["holm_wins_vs_heuristic"] = [k for k, v in out["family_holm"].items()
                                     if v["eng_diff"] > 0 and v["p_holm"] < 0.05]
    os.makedirs("experiments/policy_scale", exist_ok=True)
    json.dump(out, open("experiments/policy_scale/summary.json", "w"), indent=2, default=float)
    print("holm wins vs heuristic:", out["holm_wins_vs_heuristic"])
    print("wrote experiments/policy_scale/summary.json")
    return out


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 20480,
         tuple(int(s) for s in sys.argv[2].split(",")) if len(sys.argv) > 2 else (0, 1, 2))
