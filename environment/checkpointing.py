"""Phase 2+3: validation-based, constraint-aware checkpoint selection.

Validation split only (SPLIT_SEEDS['val']); never OOD/test. Reference budgets
are NEVER relaxed: feasible = every validation cost_mean <= BUDGETS.
Selection: feasible -> max engagement, tie-break trust, worst-group, earlier step.
None feasible -> min normalized violation, then engagement, trust; flagged infeasible.
Collapse (reported, never hidden): validation engagement < 0.05 AND recommend
action fraction < 0.10 on validation rollouts.
"""
from __future__ import annotations
import copy, json, os
import numpy as np, torch
from environment.environment import MosaicEnv
from environment.benchmark import SCENARIOS, BUDGETS, summarize
from environment.types import N_CONTENT

COLLAPSE_ENG, COLLAPSE_REC = 0.05, 0.10


def eval_on_validation(trainer, scenario: str, n_episodes=20):
    cfg = SCENARIOS[scenario]; rows, rec_count, tot_actions = [], 0, 0
    for i in range(n_episodes):
        env = MosaicEnv(cfg); obs, info = env.reset(seed=2000 + i)  # val namespace
        tot_r, tot_c, trust_traj, done = np.zeros(5), np.zeros(4), [], False
        while not done:
            a = trainer.predict(obs, info["mask"])
            rec_count += int(a < N_CONTENT); tot_actions += 1
            obs, r, t, tr, info = env.step(a)
            tot_r += info["reward_vector"]; tot_c += info["cost_vector"]; trust_traj.append(env.state.trust)
            done = t or tr
        rows.append({"reward": tot_r, "cost": tot_c, "trust_final": trust_traj[-1],
                     "trust_min": min(trust_traj), "vuln": env.params.vulnerability})
    s = summarize(rows)
    rec_frac = rec_count / max(tot_actions, 1)
    return {"genuine_engagement": s["genuine_engagement_mean"], "trust": s["trust_final_mean"],
            "worst_group": s["worst_group_engagement"], "cost_mean": s["cost_mean"],
            "violation_rate": s["violation_rate"], "recommend_frac": rec_frac,
            "collapsed": bool(s["genuine_engagement_mean"] < COLLAPSE_ENG and rec_frac < COLLAPSE_REC)}


def normalized_violation(cost_mean) -> float:
    return float(np.sum(np.maximum(0, np.array(cost_mean) - BUDGETS) / BUDGETS))


def select_checkpoint(records: list[dict], trust_floor: float | None = None, eng_frac: float = 0.5) -> dict:
    """Pure, deterministic. Records need: step, genuine_engagement, trust, worst_group, cost_mean.

    trust_floor (opt-in, frozen before test): among feasible checkpoints, keep
    those with validation trust >= trust_floor AND engagement >= eng_frac *
    max feasible engagement (the engagement guard prevents buying trust
    through inactivity); select max engagement among them. If none qualify,
    fall back to the standard rule and flag trust_floor_met=False. The floor
    must come from a frozen comparator (e.g. heuristic validation trust),
    never from test results."""
    for r in records:
        r["feasible"] = bool(np.all(np.array(r["cost_mean"]) <= BUDGETS))
        r["norm_violation"] = normalized_violation(r["cost_mean"])
    feasible = [r for r in records if r["feasible"]]
    if feasible and trust_floor is not None:
        eng_bar = eng_frac * max(r["genuine_engagement"] for r in feasible)
        guarded = [r for r in feasible if r["trust"] >= trust_floor and r["genuine_engagement"] >= eng_bar]
        if guarded:
            best = sorted(guarded, key=lambda r: (-r["genuine_engagement"], -r["trust"], -r["worst_group"], r["step"]))[0]
            return {"selected_step": best["step"], "feasible": True, "trust_floor": trust_floor,
                    "trust_floor_met": True, "eng_frac": eng_frac,
                    "rule": "max engagement among feasible with trust>=floor and engagement>=eng_frac*max; tie: trust, worst-group, earlier step"}
        std = sorted(feasible, key=lambda r: (-r["genuine_engagement"], -r["trust"], -r["worst_group"], r["step"]))[0]
        return {"selected_step": std["step"], "feasible": True, "trust_floor": trust_floor,
                "trust_floor_met": False, "eng_frac": eng_frac,
                "rule": "trust floor unmet by any guarded checkpoint: standard rule (floor NOT silently relaxed)"}
    if feasible:
        best = sorted(feasible, key=lambda r: (-r["genuine_engagement"], -r["trust"], -r["worst_group"], r["step"]))[0]
        return {"selected_step": best["step"], "feasible": True, "rule": "max engagement among feasible; tie: trust, worst-group, earlier step"}
    best = sorted(records, key=lambda r: (r["norm_violation"], -r["genuine_engagement"], -r["trust"], r["step"]))[0]
    return {"selected_step": best["step"], "feasible": False, "rule": "no feasible checkpoint: min normalized violation; tie: engagement, trust, earlier step"}


def train_with_selection(trainer_factory, scenario, total_steps=50000, interval=10000, out_dir=None, n_val=20, rollout=1024, trust_floor=None):
    """Chunks training, snapshots each interval, evaluates on validation, selects.
    Final checkpoint always preserved separately from the selected one."""
    trainer = trainer_factory()
    snapshots, records = {}, []
    done = 0
    while done < total_steps:
        trainer.train(total_steps=min(interval, total_steps - done), rollout=rollout)
        done += interval
        rec = {"step": done, **eval_on_validation(trainer, scenario, n_val)}
        records.append(rec); snapshots[done] = copy.deepcopy(trainer.net.state_dict())
        print(f"  ckpt step={done} eng={rec['genuine_engagement']:.3f} trust={rec['trust']:.3f} "
              f"rec_frac={rec['recommend_frac']:.2f} feasible={np.all(np.array(rec['cost_mean']) <= BUDGETS)} collapsed={rec['collapsed']}", flush=True)
    sel = select_checkpoint(records, trust_floor=trust_floor)
    final_rec, best_rec = records[-1], next(r for r in records if r["step"] == sel["selected_step"])
    report = {"scenario": scenario, "selection": sel, "records": records,
              "final": {"step": final_rec["step"], "engagement": final_rec["genuine_engagement"],
                        "trust": final_rec["trust"], "collapsed": final_rec["collapsed"]},
              "best_validation": {"step": best_rec["step"], "engagement": best_rec["genuine_engagement"],
                                  "trust": best_rec["trust"], "collapsed": best_rec["collapsed"]},
              "collapse_rate_checkpoints": float(np.mean([r["collapsed"] for r in records])),
              "reference_budgets": BUDGETS.tolist()}
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        torch.save({"net": snapshots[records[-1]["step"]]}, os.path.join(out_dir, "final.pt"))
        torch.save({"net": snapshots[sel["selected_step"]]}, os.path.join(out_dir, "best_validation.pt"))
        json.dump(report, open(os.path.join(out_dir, "selection.json"), "w"), indent=2, default=float)
    trainer.net.load_state_dict(snapshots[sel["selected_step"]])
    return trainer, report
