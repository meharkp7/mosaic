"""Post-hoc: episode length + termination-reason distribution for seed-0
best/final checkpoints (id_test). Complements Phase 6 aggregates."""
from __future__ import annotations
import glob, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, torch
from environment.environment import MosaicEnv
from environment.benchmark import SCENARIOS
from environment.algorithms import PPOTrainer

out = {}
for d in sorted(glob.glob("experiments/phase6/runs/*_ent0.03_s0")):
    tag = os.path.basename(d); parts = tag.split("_")
    scenario = "_".join(parts[:2]); mode = parts[2]
    for kind, fname in (("final", "final.pt"), ("best", "best_validation.pt")):
        tr = PPOTrainer(lambda: MosaicEnv(SCENARIOS[scenario]), mode=mode, seed=0)
        tr.net.load_state_dict(torch.load(os.path.join(d, fname), weights_only=False)["net"])
        lens, reasons = [], {}
        for i in range(20):
            env = MosaicEnv(SCENARIOS[scenario]); obs, info = env.reset(seed=3000 + i); n, done = 0, False
            while not done:
                obs, _, t, tr_, info = env.step(tr.predict(obs, info["mask"])); n += 1; done = t or tr_
            lens.append(n); r = info.get("termination_reason") or "horizon"
            reasons[r] = reasons.get(r, 0) + 1
        out[f"{tag}|{kind}"] = {"ep_len_mean": float(np.mean(lens)), "termination_reasons": reasons}
json.dump(out, open("experiments/phase6/termination_summary.json", "w"), indent=2)
print(json.dumps(out, indent=1)[:1500])
