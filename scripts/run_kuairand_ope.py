"""OPE on KuaiRand random log (IPS/SNIPS/DM/DR, known propensities)."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from environment.kuairand import KuaiRandData, DEFAULT_ROOT
from environment.kuairand_ope import evaluate_policies_ope

def main():
    data = KuaiRandData(os.environ.get("KUAIRAND_ROOT", DEFAULT_ROOT))
    out = evaluate_policies_ope(data, split="test", max_users=2000)
    for k, v in out["policies"].items():
        print(f"{k:15s} IPS={v['ips']:.4f} SNIPS={v['snips']:.4f} DM={v['dm']:.4f} DR={v['dr']:.4f} CI[{v['dr_ci95'][0]:.3f},{v['dr_ci95'][1]:.3f}] (n={v['n_users_used']})")
    os.makedirs("experiments/kuairand", exist_ok=True)
    json.dump(out, open("experiments/kuairand/ope_results.json", "w"), indent=2, default=float)
    print("wrote experiments/kuairand/ope_results.json")

if __name__ == "__main__":
    main()
