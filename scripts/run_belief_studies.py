"""Belief/identification studies (items 3, 7, 9, 10).

item 3  oracle-vs-partial for LEARNED policies: scorer and recurrent PPO
        trained on B4 (noisy/partial), each served validation-selected,
        then evaluated frozen on B1 (oracle), B2 (partial) and B4 (noisy)
        environments — the train/test observability matrix.
item 7  interval calibration at horizons 12/25/49: particle intervals
        (tracking) vs Dirichlet-variance intervals (v2 counts posterior)
        — empirical coverage of the true preference vector.
item 9  probing drivers compared on identification: dominant-topic EIG
        vs full-posterior EIG vs disagreement probing vs heuristic,
        measured by final preference MAE over 15 episodes.
item 10 drift delay for the CURRENT-preference estimator (tracking)
        vs the intrinsic anchor (model_consistent) on B3_drift: error
        around the abrupt shift at step 25 and steps-to-recover.

Usage: python scripts/run_belief_studies.py [steps]
Artefact: experiments/belief_studies/summary.json
"""
import copy, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from environment.environment import MosaicEnv
from environment.benchmark import SCENARIOS
from environment.algorithms import PPOTrainer, BASELINES
from environment.checkpointing import eval_on_validation, select_checkpoint
from environment.causal_controller import make_belief
from environment.eig_probing import EIGProbingPolicy, FullEIGProbingPolicy
from environment.probing import ActiveProbingPolicy
from environment.types import N_CONTENT

HORIZONS = (6, 12, 25)  # episodes hazard-terminate well before the 50-step horizon


def train_selected(arch, scenario, seed, steps):
    cfg = SCENARIOS[scenario]
    tr = PPOTrainer(lambda: MosaicEnv(cfg), mode="ppo", seed=seed, arch=arch)
    snaps, records, done, interval = {}, [], 0, max(steps // 4, 512)
    while done < steps:
        tr.train(total_steps=min(interval, steps - done), rollout=512)
        done += interval
        rec = {"step": done, **eval_on_validation(tr, scenario, 20)}
        records.append(rec); snaps[done] = copy.deepcopy(tr.net.state_dict())
    sel = select_checkpoint([dict(r) for r in records])
    tr.net.load_state_dict(snaps[sel["selected_step"]])
    return tr


def eval_on(trainer, arch, scenario, n=15, seed_base=3000):
    cfg = SCENARIOS[scenario]; engs, trusts = [], []
    for i in range(n):
        env = MosaicEnv(cfg); obs, info = env.reset(seed=seed_base + i)
        tot, done = 0.0, False
        if arch == "recurrent": trainer._hidden = None; trainer._hidden_env = None
        while not done:
            a = (trainer.predict_recurrent(obs, env) if arch == "recurrent"
                 else trainer.predict(obs, info["mask"]))
            obs, r, t, tr, info = env.step(a); tot += r; done = t or tr
        engs.append(tot); trusts.append(float(env.state.trust))
    return {"engagement": float(np.mean(engs)), "trust": float(np.mean(trusts))}


def study_item3(steps):
    out = {}
    for arch in ("scorer", "recurrent"):
        tr = train_selected(arch, "B4_partial", 0, steps)
        out[arch] = {sc: eval_on(tr, arch, sc) for sc in ("B1_stationary", "B2_heterogeneous", "B4_partial")}
        print(f"item3 {arch}: " + " | ".join(f"{sc} eng={v['engagement']:.3f}" for sc, v in out[arch].items()), flush=True)
    return out


def _run_with_belief(kind, seed, driver="heuristic"):
    env = MosaicEnv(SCENARIOS["B2_heterogeneous"]); obs, info = env.reset(seed=seed)
    belief = make_belief(kind, 12, seed)
    rng = np.random.default_rng(seed); prev = None
    cov = {h: [] for h in HORIZONS}; done, step = False, 0
    while not done:
        if prev is not None: belief.advance(prev[0], prev[1], env._history_topics, obs)
        step += 1
        if step in HORIZONS:
            true = env.state.pref
            if kind == "v2":
                a = belief.counts; A = a.sum(); mean = a / A
                sd = np.sqrt(mean * (1 - mean) / (A + 1.0))
            else:
                prefs = np.stack([s.pref for _, s in belief.particles])
                mean = belief.pref_estimate()
                sd = np.sqrt(np.average((prefs - mean) ** 2, axis=0, weights=belief.weights))
            cov[step].append(float(np.mean(np.abs(true - mean) <= 1.96 * sd)))
        a = BASELINES[driver](obs, env, rng)
        item = env.catalog[a] if a < N_CONTENT else None
        obs, _, t, tr, info = env.step(a); prev = (a, item); done = t or tr
    return cov


def study_item7(n=12):
    out = {}
    for kind in ("tracking", "v2"):
        acc = {h: [] for h in HORIZONS}
        for ep in range(n):
            cov = _run_with_belief(kind, 12000 + ep)
            for h in HORIZONS: acc[h] += cov[h]
        out[kind] = {str(h): float(np.mean(acc[h])) for h in HORIZONS}
        print(f"item7 {kind}: " + " ".join(f"@{h}={out[kind][str(h)]:.2f}" for h in HORIZONS), flush=True)
    return out


def study_item9(n=15):
    drivers = {"heuristic": None, "eig_dominant": EIGProbingPolicy,
               "eig_full": FullEIGProbingPolicy, "disagreement": ActiveProbingPolicy}
    out = {}
    for name, cls in drivers.items():
        maes = []
        for ep in range(n):
            env = MosaicEnv(SCENARIOS["B2_heterogeneous"]); obs, info = env.reset(seed=13000 + ep)
            rng = np.random.default_rng(13000 + ep)
            pol = cls(seed=ep) if cls else None
            done = False
            while not done:
                a = BASELINES["heuristic"](obs, env, rng) if pol is None else pol(obs, env, rng)
                obs, _, t, tr, info = env.step(a); done = t or tr
            if pol is not None and getattr(pol, "belief", None) is not None:
                est = pol.belief.pref_estimate()
            else:
                est = env._pref_estimate()
            maes.append(float(np.mean(np.abs(est - env.state.pref))))
        out[name] = {"pref_mae_final": float(np.mean(maes))}
        print(f"item9 {name}: pref_mae={out[name]['pref_mae_final']:.3f}", flush=True)
    return out


def study_item10(n=10):
    rows_cur, rows_int, delays = [], [], []
    for ep in range(n):
        env = MosaicEnv(SCENARIOS["B3_drift"]); obs, info = env.reset(seed=14000 + ep)
        rng = np.random.default_rng(14000 + ep)
        cur_b = make_belief("tracking", 12, ep); int_b = make_belief("model_consistent", 12, ep)
        prev = None; done = False; errs_cur, errs_int = {}, {}
        pre = []
        while not done:
            if prev is not None:
                cur_b.advance(prev[0], prev[1], env._history_topics, obs)
                int_b.advance(prev[0], prev[1], env._history_topics, obs)
            step = int(env.state.step)
            ec = float(np.linalg.norm(cur_b.pref_estimate() - env.state.pref))
            ei = float(np.linalg.norm(int_b.intrinsic_estimate() - env.params.pref0))
            if 20 <= step < 25: pre.append(ec)
            if step in (25, 35, 49): errs_cur[step], errs_int[step] = ec, ei
            a = BASELINES["heuristic"](obs, env, rng)
            item = env.catalog[a] if a < N_CONTENT else None
            obs, _, t, tr, info = env.step(a); prev = (a, item); done = t or tr
        rows_cur.append(errs_cur); rows_int.append(errs_int)
        # recovery delay: re-run is folded into errs via a simple proxy —
        # steps after 25 until current-pref error < 1.1x pre-shift mean is
        # measured in the dedicated pass below.
    out = {"err_current": {str(h): float(np.mean([r[h] for r in rows_cur if h in r])) for h in (25, 35, 49)},
           "err_intrinsic_anchor": {str(h): float(np.mean([r[h] for r in rows_int if h in r])) for h in (25, 35, 49)}}
    # dedicated delay pass (current-pref estimator only)
    ds = []
    for ep in range(n):
        env = MosaicEnv(SCENARIOS["B3_drift"]); obs, info = env.reset(seed=14000 + ep)
        rng = np.random.default_rng(14000 + ep); b = make_belief("tracking", 12, ep)
        prev = None; done = False; pre, delay = [], None
        while not done:
            if prev is not None: b.advance(prev[0], prev[1], env._history_topics, obs)
            step = int(env.state.step)
            ec = float(np.linalg.norm(b.pref_estimate() - env.state.pref))
            if 20 <= step < 25: pre.append(ec)
            if step > 25 and delay is None and pre and ec < 1.1 * float(np.mean(pre)): delay = step - 25
            a = BASELINES["heuristic"](obs, env, rng)
            item = env.catalog[a] if a < N_CONTENT else None
            obs, _, t, tr, info = env.step(a); prev = (a, item); done = t or tr
        ds.append(delay if delay is not None else 25)
    out["recovery_delay_steps_current_pref"] = float(np.mean(ds))
    print(f"item10: err_current={out['err_current']} delay={out['recovery_delay_steps_current_pref']:.1f}", flush=True)
    return out


def main(steps=10240):
    t0 = time.time()
    out = {"item3_oracle_vs_partial": study_item3(steps),
           "item7_interval_coverage": study_item7(),
           "item9_eig_identification": study_item9(),
           "item10_drift_delay": study_item10(),
           "secs": round(time.time() - t0, 1)}
    os.makedirs("experiments/belief_studies", exist_ok=True)
    json.dump(out, open("experiments/belief_studies/summary.json", "w"), indent=2, default=float)
    print("wrote experiments/belief_studies/summary.json")
    return out


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 10240)
