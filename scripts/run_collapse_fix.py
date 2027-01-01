"""Training-side collapse fix evidence: adv_groupwise on/off under the
checkpoint-selection protocol, 3 seeds, adaptive mode, B2. Lambda stays 0
in this regime (episode costs below tightened budgets), so collapse is a
meta-action advantage-basin effect, not a lambda effect (lam_cap/lam_lr
ablations were trajectory-identical)."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from environment.environment import MosaicEnv
from environment.benchmark import SCENARIOS
from environment.algorithms import PPOTrainer
from environment.checkpointing import train_with_selection

def main():
    cfg = SCENARIOS["B2_heterogeneous"]; rows = []
    for seed in (0, 1, 2):
        for gw in (False, True):
            factory = lambda g=gw, s=seed: PPOTrainer(lambda: MosaicEnv(cfg), mode="adaptive", seed=s, adv_groupwise=g)
            _, rep = train_with_selection(factory, "B2_heterogeneous", total_steps=12288, interval=4096, n_val=12, rollout=512)
            rows.append({"seed": seed, "adv_groupwise": gw, "final_eng": rep["final"]["engagement"],
                         "final_collapsed": rep["final"]["collapsed"], "selected_eng": rep["best_validation"]["engagement"]})
            print(rows[-1], flush=True)
    os.makedirs("experiments/v1_freeze", exist_ok=True)
    json.dump({"rows": rows}, open("experiments/v1_freeze/collapse_fix.json", "w"), indent=2)
    print("wrote experiments/v1_freeze/collapse_fix.json")

if __name__ == "__main__":
    main()
